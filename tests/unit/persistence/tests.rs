use std::sync::Arc;

use futures::{FutureExt, TryStreamExt};
use tc_ir::Transact;
use tc_value::{NumberType, Value, ValueType};

use super::*;
use crate::btree::{BTree, BTreeColumnSchema, BTreeSchema};
use crate::test::{TempRoot, TestTxn, init_root, load_roots, tx};

type File = crate::PersistentFile;
type BlockRange = std::ops::Range<u64>;

struct Delta(Arc<storage::Allocation<File>>);

impl NativeDelta for Delta {
    type File = File;

    fn allocation(&self) -> &Arc<storage::Allocation<File>> {
        &self.0
    }

    async fn units(&self) -> io::Result<u64> {
        Ok(1)
    }
}

async fn initialized_store(name: &str) -> (Arc<TempRoot>, Arc<storage::Store<File>>) {
    let root = init_root(name);
    let (dir, _) = load_roots(&root);
    let store = storage::Store::create(dir).await.unwrap();
    store.initialize().await.unwrap();
    (root, store)
}

#[tokio::test]
async fn cancelled_replay_releases_its_exact_id_exemption() {
    let (_root, store) = initialized_store("cancelled-replay").await;
    let semaphore = Semaphore::<_, _, BlockRange>::new(collate::Collator::<u64>::default());
    let versions = Versions::new();
    let older = tx(1);
    versions
        .pending(tx(3), || async {
            Ok(Arc::new(Delta(store.allocate().await?)))
        })
        .await
        .unwrap();
    versions
        .commit_durable(&store, &semaphore, tx(3))
        .await
        .unwrap();

    {
        let replay = versions.recover(&store, &semaphore, older, || async {
            let _permit = versions.try_write(&semaphore, older, 0..1)?;
            let error = versions.try_write(&semaphore, tx(2), 1..2).err().unwrap();
            assert_eq!(error.code(), tc_error::ErrorKind::Conflict);
            std::future::pending().await
        });

        assert!(std::pin::pin!(replay).now_or_never().is_none());
    }

    let error = versions.try_write(&semaphore, older, 0..1).err().unwrap();
    assert_eq!(error.code(), tc_error::ErrorKind::Conflict);
    versions
        .rollback_durable(&store, &semaphore, &older)
        .await
        .unwrap();
}

#[tokio::test]
async fn publication_metadata_preserves_identity_and_rejects_ambiguous_roots() {
    let id = tx(10);
    let earlier = tx(9);
    for (input, valid) in [
        ("[1,0,null,[]]".to_string(), true),
        (format!(r#"[1,1,"{id}","version",0]"#), true),
        (format!(r#"[1,0,"{id}",[["{earlier}","version",8]]]"#), true),
        ("[2,0,null,[]]".to_string(), false),
        ("[1,0,null]".to_string(), false),
        ("[1,0,null,[],0]".to_string(), false),
        (format!(r#"[1,0,null,[["{id}","version",1]]]"#), false),
        (
            format!(r#"[1,0,"{earlier}",[["{id}","version",1]]]"#),
            false,
        ),
        (
            format!(r#"[1,0,"{id}",[["{earlier}","left",1],["{id}","right",1]]]"#),
            false,
        ),
        (
            format!(r#"[1,0,"{id}",[["{id}","left",8],["{earlier}","right",1]]]"#),
            false,
        ),
        (format!(r#"[1,0,"{id}",[["{id}","version",0]]]"#), false),
        (format!(r#"[1,1,"{id}","version",1,0]"#), false),
    ] {
        let result = destream_json::try_decode::<_, _, crate::CollectionMetadata>(
            (),
            futures::stream::iter([Ok::<_, io::Error>(input.into_bytes().into())]),
        )
        .await;

        assert_eq!(result.is_ok(), valid);
        if let Ok(metadata) = result {
            let decoded: crate::CollectionMetadata =
                tbon::de::try_decode((), tbon::en::encode(&metadata).unwrap())
                    .await
                    .unwrap();

            let original = tbon::en::encode(&metadata)
                .unwrap()
                .try_fold(Vec::new(), |mut bytes, chunk| async move {
                    bytes.extend_from_slice(&chunk);
                    Ok(bytes)
                })
                .await
                .unwrap();

            let encoded = tbon::en::encode(&decoded)
                .unwrap()
                .try_fold(Vec::new(), |mut bytes, chunk| async move {
                    bytes.extend_from_slice(&chunk);
                    Ok(bytes)
                })
                .await
                .unwrap();

            assert_eq!(encoded, original);
        }
    }
}

#[tokio::test]
async fn waiting_snapshot_sees_commit_after_reservation_release() {
    let (_root, store) = initialized_store("snapshot-after-commit").await;
    let semaphore = Semaphore::<_, _, BlockRange>::new(collate::Collator::<u64>::default());
    let versions = Versions::new();
    let id = tx(10);
    let delta = {
        let _permit = versions.try_write(&semaphore, id, 0..1).unwrap();
        versions
            .pending(id, || async {
                Ok(Arc::new(Delta(store.allocate().await?)))
            })
            .await
            .unwrap()
    };

    let mut reader = std::pin::pin!(versions.read_snapshot(&semaphore, tx(11), 0..1));
    assert!(futures::poll!(&mut reader).is_pending());

    let (commit, snapshot) = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        futures::future::join(versions.commit_durable(&store, &semaphore, id), reader),
    )
    .await
    .unwrap();

    commit.unwrap();
    let (_permit, visible) = snapshot.unwrap();
    assert_eq!(visible.len(), 1);
    assert!(Arc::ptr_eq(&visible[0], &delta));
}

#[tokio::test]
async fn poisoned_state_fails_closed() {
    let owner = Versions::<()>::new();
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _state = owner.state.write().unwrap();
        panic!("injected state failure");
    }));

    assert!(poisoned.is_err());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || owner.visible_snapshot(tx(10))
        ))
        .is_err()
    );

    assert!(owner.state.is_poisoned());
}

#[tokio::test]
async fn interrupted_publication_requires_reopen_and_discards_unaccepted_versions() {
    let root = init_root("interrupted-native-publication");
    let (dir, _) = load_roots(&root);
    let store = storage::Store::<File>::create(dir.clone()).await.unwrap();

    dir.sync_all().await.unwrap();
    assert!(
        storage::Store::load(dir)
            .await
            .err()
            .unwrap()
            .requires_recovery()
    );
    store.initialize().await.unwrap();
    let allocation = store.allocate().await.unwrap();
    let owner = Versions::new();
    let semaphore =
        Semaphore::<_, _, std::ops::Range<u64>>::new(collate::Collator::<u64>::default());
    owner
        .pending(tx(10), || async { Ok(Arc::new(Delta(allocation.clone()))) })
        .await
        .unwrap();

    {
        let held = allocation.dir().write().await;
        let mut commit = Box::pin(owner.commit_durable(&store, &semaphore, tx(10)));

        assert!(commit.as_mut().now_or_never().is_none());
        drop(commit);
        drop(held);
    }

    assert!(
        owner
            .visible_snapshot(tx(11))
            .err()
            .unwrap()
            .requires_recovery()
    );

    drop(owner);
    drop(allocation);
    drop(store);
    let cache = freqfs::Cache::<crate::PersistentFile>::new(
        16 * 1024 * 1024,
        None,
        0,
        std::time::Duration::from_secs(3),
    );

    let store = storage::Store::load(cache.load(root.join("persistent")).unwrap())
        .await
        .unwrap();

    assert!(store.receipts(None).await.unwrap().is_empty());
    store.reclaim().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn durable_versions_reopen_and_compact_without_invalidating_readers() {
    Box::pin(async {
        let root = init_root("native-durable-versions");
        let (dir, txn) = load_roots(&root);
        let schema = BTreeSchema::try_from(vec![BTreeColumnSchema {
            name: "key".into(),
            dtype: ValueType::Number(NumberType::Number),
        }])
        .unwrap();

        let tree = BTree::<TestTxn>::create(dir, schema.clone()).await.unwrap();
        for n in 10..13 {
            tree.insert_row(&txn.with_id(tx(n)), vec![Value::from(u64::from(n))])
                .await
                .unwrap();

            tree.commit(tx(n)).await.unwrap();
        }

        let keys = tree.keys(tx(13)).await.unwrap();
        tree.finalize(&tx(12)).await.unwrap();
        assert_eq!(
            keys.try_collect::<Vec<_>>().await.unwrap(),
            vec![vec![10u64.into()], vec![11u64.into()], vec![12u64.into()]]
        );

        tree.finalize(&tx(13)).await.unwrap();
        drop(tree);
        let cache = freqfs::Cache::<crate::PersistentFile>::new(
            16 * 1024 * 1024,
            None,
            0,
            std::time::Duration::from_secs(3),
        );

        let tree = BTree::<TestTxn>::load(cache.load(root.join("persistent")).unwrap(), schema)
            .await
            .unwrap();

        assert_eq!(tree.count(tx(14)).await.unwrap(), 3);
        let collection = crate::Collection::BTree(Box::new(tree));
        collection
            .recover(tx(12), || async {
                panic!("a durable decision must not replay")
            })
            .await
            .unwrap();

        // Fully cancelled insertions must not accumulate historical deletion keys.
        let crate::Collection::BTree(tree) = collection else {
            unreachable!()
        };

        for key in 10u64..13 {
            tree.delete_row(&txn.with_id(tx(15)), vec![key.into()])
                .await
                .unwrap();
        }

        tree.commit(tx(15)).await.unwrap();
        tree.finalize(&tx(15)).await.unwrap();
        assert_eq!(tree.count(tx(16)).await.unwrap(), 0);
        drop(tree);
        let cache = freqfs::Cache::<crate::PersistentFile>::new(
            16 * 1024 * 1024,
            None,
            0,
            std::time::Duration::from_secs(3),
        );

        let store = storage::Store::load(cache.load(root.join("persistent")).unwrap())
            .await
            .unwrap();

        assert!(store.frontier().await.unwrap().1.is_empty());
    })
    .await;
}

// Fault and stack-depth fixtures inspect the lock without exposing it in production.
impl<D> Versions<D> {
    pub(crate) fn hold_state_for_test(&self) -> impl Drop + '_ {
        self.write_state()
    }

    pub(crate) fn state_unlocked_for_test(&self) -> bool {
        self.state.try_write().is_ok()
    }

    pub(crate) fn finalized_for_test(&self) -> Option<TxnId> {
        self.read_state().finalized
    }

    pub(crate) fn pending_for_test(&self, id: TxnId) -> Arc<D> {
        self.read_state().pending[&id].clone()
    }

    pub(crate) fn has_pending_for_test(&self) -> bool {
        !self.read_state().pending.is_empty()
    }

    pub(crate) fn seed_committed_for_test(&self, versions: impl Iterator<Item = (TxnId, Arc<D>)>) {
        let mut state = self.write_state();
        state.pending.clear();
        state
            .committed
            .extend(versions.map(|(id, delta)| (id, Some(delta))));
    }
}

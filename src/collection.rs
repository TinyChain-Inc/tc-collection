use async_hash::{Digest, Hash, SequenceHash, Sha256};
use futures::{Stream, StreamExt, TryStream, TryStreamExt};
use safecast::{CastFrom, TryCastFrom};
use tc_error::{TCError, TCResult};
use tc_ir::{Sha256Hash, Transact, TxnId, Typed};
use tc_value::{Value, class::NativeClass};

use crate::{
    CollectionType,
    btree::{BTree, BTreeSchema},
    route::CollectionState,
    table::{PersistentTable, Table},
    tensor::Tensor,
};

fn hash_collection(descriptor: (pathlink::PathBuf, Value), contents: Sha256Hash) -> Sha256Hash {
    let mut digest = Sha256::new();
    digest.update(Hash::<Sha256>::hash(&descriptor.0));
    digest.update(Hash::<Sha256>::hash(Typed(&descriptor.1)));
    digest.update(contents);
    digest.finalize()
}

/// Schema required to strictly reopen a native persistent collection.
#[derive(Clone, Debug)]
pub enum CollectionSchema {
    BTree(BTreeSchema),
    Table(crate::table::TableSchema),
    Tensor(crate::tensor::TensorSchema),
}

impl From<CollectionSchema> for (pathlink::PathBuf, Value) {
    fn from(schema: CollectionSchema) -> Self {
        match schema {
            CollectionSchema::BTree(columns) => (
                crate::BTreeType.path(),
                Value::Tuple(columns.columns().iter().cloned().map(Value::from).collect()),
            ),
            CollectionSchema::Table(schema) => (crate::TableType.path(), Value::cast_from(schema)),
            CollectionSchema::Tensor(schema) => (crate::TensorType.path(), schema.into()),
        }
    }
}

impl TryFrom<(pathlink::PathBuf, Value)> for CollectionSchema {
    type Error = tc_error::TCError;

    fn try_from((path, schema): (pathlink::PathBuf, Value)) -> Result<Self, Self::Error> {
        let class = crate::CollectionType::from_path(&path)
            .ok_or_else(|| tc_error::TCError::bad_request("invalid collection class"))?;

        match class {
            crate::CollectionType::BTree(_) => BTreeSchema::try_from(schema).map(Self::BTree),
            crate::CollectionType::Table(_) => {
                crate::table::TableSchema::try_from(schema).map(Self::Table)
            }
            crate::CollectionType::Tensor(_) => {
                crate::tensor::TensorSchema::try_from(schema).map(Self::Tensor)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum Collection<Txn: crate::StorageContext> {
    BTree(Box<BTree<Txn>>),
    Table(Box<Table<Txn>>),
    Tensor(Tensor<Txn>),
}

macro_rules! dispatch {
    ($collection:expr, $owner:ident => $body:expr) => {
        match $collection {
            Self::BTree(owner) => {
                let $owner = owner.as_ref();
                $body
            }
            Self::Table(owner) => {
                let $owner = owner.as_ref();
                $body
            }
            Self::Tensor($owner) => $body,
        }
    };
}

impl<Txn: crate::StorageContext> From<Tensor<Txn>> for Collection<Txn> {
    fn from(tensor: Tensor<Txn>) -> Self {
        Self::Tensor(tensor)
    }
}

impl<Txn: crate::StorageContext> From<BTree<Txn>> for Collection<Txn> {
    fn from(tree: BTree<Txn>) -> Self {
        Self::BTree(Box::new(tree))
    }
}

impl<Txn: crate::StorageContext> From<PersistentTable<Txn>> for Collection<Txn> {
    fn from(table: PersistentTable<Txn>) -> Self {
        Self::Table(Box::new(table.into()))
    }
}

impl<Txn: crate::StorageContext> TryCastFrom<Collection<Txn>> for Tensor<Txn> {
    fn can_cast_from(collection: &Collection<Txn>) -> bool {
        matches!(collection, Collection::Tensor(_))
    }

    fn opt_cast_from(collection: Collection<Txn>) -> Option<Self> {
        match collection {
            Collection::Tensor(tensor) => Some(tensor),
            Collection::BTree(_) | Collection::Table(_) => None,
        }
    }
}

impl<Txn: crate::StorageContext> From<Table<Txn>> for Collection<Txn> {
    fn from(table: Table<Txn>) -> Self {
        Self::Table(Box::new(table))
    }
}

impl<Txn: crate::StorageContext> Collection<Txn> {
    /// Construct a fresh collection from its schema and a pull-driven stream.
    pub async fn from_rows(
        txn: &Txn,
        class: CollectionType,
        schema: Value,
        rows: impl Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        match class {
            CollectionType::BTree(_) => {
                let schema = BTreeSchema::try_from(schema)?;
                BTree::from_values(txn, schema, rows).await.map(Self::from)
            }
            CollectionType::Table(_) => Table::from_values(txn, schema, rows).await.map(Self::from),
            CollectionType::Tensor(_) => Tensor::from_rows(txn, schema, rows).await.map(Self::from),
        }
    }

    pub(crate) async fn rows(
        &self,
        txn_id: TxnId,
    ) -> TCResult<impl Stream<Item = TCResult<Vec<Value>>> + Send> {
        let rows = match self {
            Self::BTree(tree) => tree.keys(txn_id).await?.boxed(),
            Self::Table(table) => table
                .rows(txn_id)
                .await?
                .map_ok(|row| row.into_vec())
                .map_err(TCError::from)
                .boxed(),
            Self::Tensor(_) => {
                return Err(TCError::bad_request("expected a BTree or Table source"));
            }
        };

        Ok(rows)
    }

    pub fn class(&self) -> crate::CollectionType {
        match self {
            Self::BTree(_) => crate::BTreeType.into(),
            Self::Table(_) => crate::TableType.into(),
            Self::Tensor(_) => crate::TensorType.into(),
        }
    }

    pub fn schema(&self) -> tc_error::TCResult<CollectionSchema> {
        match self {
            Self::BTree(view) => Ok(CollectionSchema::BTree(view.schema().clone())),
            Self::Table(table) => Ok(CollectionSchema::Table(table.schema().clone())),
            Self::Tensor(tensor) => tensor.schema().map(CollectionSchema::Tensor),
        }
    }

    /// Create an unpublished persistent collection in caller-delegated empty storage.
    pub async fn create(
        dir: freqfs::DirLock<Txn::File>,
        schema: CollectionSchema,
    ) -> tc_error::TCResult<Self> {
        match schema {
            CollectionSchema::BTree(schema) => Ok(BTree::create(dir, schema).await?.into()),
            CollectionSchema::Table(schema) => {
                Ok(PersistentTable::try_new(dir, schema).await?.into())
            }
            CollectionSchema::Tensor(schema) => Tensor::create(dir, schema).await.map(Self::Tensor),
        }
    }

    /// Strictly load native storage using its recorded semantic schema.
    pub async fn load(
        dir: freqfs::DirLock<Txn::File>,
        schema: CollectionSchema,
    ) -> tc_error::TCResult<Self> {
        match schema {
            CollectionSchema::BTree(schema) => Ok(Box::pin(BTree::load(dir, schema)).await?.into()),
            CollectionSchema::Tensor(schema) => {
                Box::pin(Tensor::load(dir, schema)).await.map(Self::Tensor)
            }
            CollectionSchema::Table(schema) => Box::pin(PersistentTable::load(dir, schema))
                .await
                .map(Self::from)
                .map_err(Into::into),
        }
    }

    /// Hash the class, logical schema, and contents without encoding.
    pub async fn hash(&self, txn_id: TxnId) -> tc_error::TCResult<Sha256Hash> {
        match self {
            Self::Tensor(tensor) => {
                let (schema, contents) = tensor.hash_semantic(txn_id).await?;
                Ok(hash_collection(
                    CollectionSchema::Tensor(schema).into(),
                    contents,
                ))
            }
            _ => self.hash_native_capture(txn_id).await,
        }
    }

    /// Hash a native capture with its reopening descriptor for local integrity checks.
    pub async fn hash_native_capture(&self, txn_id: TxnId) -> tc_error::TCResult<Sha256Hash> {
        let descriptor = self.schema()?.into();
        let hash = match self {
            Self::BTree(view) => hash_rows(Box::pin(view.keys(txn_id)).await?).await?,
            Self::Table(table) => hash_rows(Box::pin(table.rows(txn_id)).await?).await?,
            Self::Tensor(tensor) => Box::pin(tensor.hash_contents(txn_id)).await?,
        };

        Ok(hash_collection(descriptor, hash))
    }

    /// Complete accepted recovery work on an exclusively owned, unpublished value.
    /// A durable decision skips the callback; otherwise it runs once before commit.
    pub async fn recover<Replay, Replayed>(
        &self,
        id: TxnId,
        replay: Replay,
    ) -> tc_error::TCResult<()>
    where
        Replay: FnOnce() -> Replayed + Send,
        Replayed: std::future::Future<Output = tc_error::TCResult<()>> + Send,
    {
        dispatch!(self, owner => owner.recover(id, replay).await)
    }

    /// Whether this value is a full persistent collection owner.
    pub fn is_persistent(&self) -> bool {
        dispatch!(self, owner => owner.is_persistent())
    }
}

async fn hash_rows<R, E>(
    mut rows: impl TryStream<Ok = R, Error = E> + Unpin,
) -> tc_error::TCResult<Sha256Hash>
where
    R: AsRef<[Value]>,
    E: Into<tc_error::TCError>,
{
    let mut digest = SequenceHash::<Sha256>::default();
    let mut remaining = 128;
    while let Some(row) = rows.try_next().await.map_err(Into::into)? {
        let mut fields = SequenceHash::<Sha256>::default();
        for value in row.as_ref() {
            fields.update_hash(&Hash::<Sha256>::hash(Typed(value)));
        }

        digest.update_hash(&fields.finish());
        drop(row);
        remaining -= 1;
        if remaining == 0 {
            tokio::task::yield_now().await;
            remaining = 128;
        }
    }

    Ok(digest.finish())
}

impl<Txn: crate::StorageContext> crate::Restore for Collection<Txn> {
    type Txn = Txn;

    /// Stage a same-kind, same-schema native replacement in the caller's transaction.
    async fn restore(&self, txn: &Txn, source: &Self) -> tc_error::TCResult<()> {
        match (self, source) {
            (Self::BTree(target), Self::BTree(source)) => target.restore(txn, source).await,
            (Self::Table(target), Self::Table(source)) => target.restore(txn, source).await,
            (Self::Tensor(target), Self::Tensor(source)) => target.restore(txn, source).await,
            _ => Err(tc_error::TCError::bad_request(
                "unsupported collection restoration",
            )),
        }
    }
}

impl<Txn: crate::StorageContext> crate::CopyFrom<&Collection<Txn>> for Collection<Txn> {
    type Txn = Txn;

    async fn copy_from(
        txn: &Txn,
        dir: freqfs::DirLock<Txn::File>,
        source: &Collection<Txn>,
    ) -> tc_error::TCResult<Self> {
        match source {
            Self::BTree(view) => BTree::copy_from(txn, dir, view.as_ref())
                .await
                .map(Self::from),
            Self::Table(table) => PersistentTable::copy_from(txn, dir, table.as_ref())
                .await
                .map(Self::from),
            Self::Tensor(tensor) => Tensor::copy_from(txn, dir, tensor).await.map(Self::Tensor),
        }
    }
}

impl<Txn: crate::StorageContext> Transact for Collection<Txn> {
    async fn commit(&self, txn_id: TxnId) -> tc_error::TCResult<()> {
        dispatch!(self, owner => Transact::commit(owner, txn_id).await)
    }

    fn rollback(
        &self,
        txn_id: &TxnId,
    ) -> impl std::future::Future<Output = tc_error::TCResult<()>> + Send {
        let txn_id = *txn_id;
        async move { dispatch!(self, owner => Transact::rollback(owner, &txn_id).await) }
    }

    fn finalize(
        &self,
        txn_id: &TxnId,
    ) -> impl std::future::Future<Output = tc_error::TCResult<()>> + Send {
        let txn_id = *txn_id;
        async move { dispatch!(self, owner => Transact::finalize(owner, &txn_id).await) }
    }
}

impl<S, Txn> tc_ir::Route<S> for Collection<Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn route<'a>(
        &'a self,
        path: &[pathlink::PathSegment],
    ) -> Option<Box<dyn tc_ir::Handler<'a, S> + 'a>> {
        dispatch!(self, owner => tc_ir::Route::route(owner, path))
    }
}

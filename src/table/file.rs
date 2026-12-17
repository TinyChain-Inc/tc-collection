//! Transactional row ownership over native indexed Tables.
//!
//! `Versions` decides visibility and lifecycle; native b-table owners maintain
//! indexes in canonical storage and each delta. Deletes retain the baseline row
//! so scans through any index can suppress its old entry before adding the new
//! row. See TRANSACTIONAL_COLLECTION_CONTRACT.md for caller obligations.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use b_table::{Range, Row, TableLock};
use b_tree::BTreeLock;
use freqfs::DirLock;
use futures::{Stream, StreamExt, TryStreamExt, stream::BoxStream};
use tc_error::{TCError, TCResult};
use tc_ir::{Id, Transact, TxnId};
use tc_value::{Value, ValueCollator};

use super::Table;
use super::schema::{TableIndexSchema, TableSchema};
use super::stream::Rows;
use super::view::TableSlice;
use crate::persistence::storage::{Allocation, Store};
use crate::persistence::{NativeDelta, Versions};
use crate::stream::{Overlay, batches};

type RowsResult = std::io::Result<BoxStream<'static, Result<Row<Value>, std::io::Error>>>;
type TableFile<F> = TableLock<TableSchema, TableIndexSchema, ValueCollator, F>;

fn scan_rows<F: crate::CollectionFile>(
    table: &TableFile<F>,
    range: Range<Id, Value>,
    order: &[Id],
    reverse: bool,
) -> BoxStream<'static, std::io::Result<Row<Value>>> {
    let source = Arc::new((table.clone(), range, order.to_vec()));
    batches(move |after: Option<b_tree::Key<Value>>| {
        let source = source.clone();
        async move {
            let (table, range, order) = &*source;
            table
                .read()
                .await
                .read_batch(range.clone(), order, reverse, after.as_deref())
                .await
        }
    })
}

async fn upsert<F: crate::CollectionFile>(
    table: &TableFile<F>,
    key: Vec<Value>,
    values: Vec<Value>,
) -> std::io::Result<bool> {
    table
        .write()
        .await
        .upsert(key, values)
        .await
        .map_err(|error| {
            if error.requires_recovery() {
                freqfs::IntegrityError::mark(std::io::Error::other(error))
            } else {
                std::io::Error::other(error)
            }
        })
}

async fn delete_row<F: crate::CollectionFile>(
    table: &TableFile<F>,
    key: &[Value],
) -> std::io::Result<()> {
    table.write().await.delete_row(key).await.map(|_| ())
}

struct Delta<F: crate::CollectionFile> {
    storage: Arc<Allocation<F>>,
    // A lookup distinguishes untouched (None), deleted (Some(None)), and replaced
    // (Some(Some(row))). Inserts take precedence when both tables contain a key.
    inserts: TableFile<F>,
    deletes: TableFile<F>,
}

impl<F: crate::CollectionFile> Delta<F> {
    async fn load(schema: TableSchema, storage: Arc<Allocation<F>>) -> TCResult<Arc<Self>> {
        let (inserts, deletes) = {
            let dir = storage.dir().read().await;
            (
                dir.get_dir("inserts")
                    .cloned()
                    .ok_or_else(|| freqfs::IntegrityError::invalid_data("missing inserts"))?,
                dir.get_dir("deletes")
                    .cloned()
                    .ok_or_else(|| freqfs::IntegrityError::invalid_data("missing deletes"))?,
            )
        };

        let inserts = TableLock::load(schema.clone(), ValueCollator::default(), inserts)?;
        let deletes = TableLock::load(schema, ValueCollator::default(), deletes)?;
        inserts.validate().await?;
        deletes.validate().await?;
        Ok(Arc::new(Self {
            storage,
            inserts,
            deletes,
        }))
    }

    async fn lookup(&self, key: &[Value]) -> std::io::Result<Option<Option<Row<Value>>>> {
        if let Some(row) = self.inserts.get_row(key).await? {
            return Ok(Some(Some(row)));
        }

        if self.deletes.contains(key).await? {
            return Ok(Some(None));
        }

        Ok(None)
    }

    /// Start an ordinary delta with empty insert and delete storage.
    async fn create(
        schema: TableSchema,
        storage: Arc<Allocation<F>>,
    ) -> std::io::Result<Arc<Self>> {
        let (inserts, deletes) = {
            let mut dir = storage.dir().write().await;
            (
                dir.get_or_create_dir("inserts".to_owned())?,
                dir.get_or_create_dir("deletes".to_owned())?,
            )
        };

        Ok(Arc::new(Self {
            storage,
            inserts: TableLock::create(schema.clone(), tc_value::ValueCollator::default(), inserts)
                .await?,
            deletes: TableLock::create(schema, tc_value::ValueCollator::default(), deletes).await?,
        }))
    }

    async fn upsert(&self, key: Vec<Value>, values: Vec<Value>) -> std::io::Result<()> {
        upsert(&self.inserts, key, values).await?;
        Ok(())
    }

    async fn is_changed(&self, key: &[Value]) -> std::io::Result<bool> {
        Ok(self.inserts.contains(key).await? || self.already_deleted(key).await?)
    }

    async fn delete_from_inserts(&self, key: &[Value]) -> std::io::Result<()> {
        delete_row(&self.inserts, key).await
    }

    async fn add_to_deletes(&self, key: Vec<Value>, values: Vec<Value>) -> std::io::Result<()> {
        upsert(&self.deletes, key, values).await.map(|_| ())
    }

    async fn already_deleted(&self, key: &[Value]) -> std::io::Result<bool> {
        self.deletes.contains(key).await
    }

    async fn preserve_original(
        &self,
        key: &[Value],
        values: impl FnOnce() -> Vec<Value> + Send,
    ) -> std::io::Result<()> {
        if !self.is_changed(key).await? {
            self.add_to_deletes(key.to_vec(), values()).await?;
        }

        Ok(())
    }

    // Compose deltas in transaction order during finalization.
    async fn apply_to_pending(&self, pending: &Self) -> std::io::Result<()> {
        let key_len = self.inserts.schema().key().len();
        let mut deletes = scan_rows(&self.deletes, Range::default(), &[], false);
        while let Some(row) = deletes.try_next().await? {
            let mut key = row.into_vec();
            let values = key.split_off(key_len);
            pending.preserve_original(&key, || values).await?;
            pending.delete_from_inserts(&key).await?;
        }

        drop(deletes);
        let mut inserts = scan_rows(&self.inserts, Range::default(), &[], false);
        while let Some(row) = inserts.try_next().await? {
            let mut key = row.into_vec();
            let values = key.split_off(key_len);
            pending.upsert(key, values).await?;
        }

        Ok(())
    }
}

pub struct PersistentTable<Txn: crate::StorageContext> {
    canonical: Arc<TableFile<Txn::File>>,
    store: Arc<Store<Txn::File>>,
    versions: Versions<Delta<Txn::File>>,
    semaphore: txn_lock::semaphore::Semaphore<
        TxnId,
        b_tree::RangeCollator<ValueCollator>,
        txn_lock::set::Range<Vec<Value>>,
    >,
    txn: PhantomData<Txn>,
}

impl<Txn: crate::StorageContext> Clone for PersistentTable<Txn> {
    fn clone(&self) -> Self {
        Self {
            canonical: self.canonical.clone(),
            store: self.store.clone(),
            versions: self.versions.clone(),
            semaphore: self.semaphore.clone(),
            txn: PhantomData,
        }
    }
}

impl<Txn: crate::StorageContext> fmt::Debug for PersistentTable<Txn> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PersistentTable")
            .field("schema", &self.schema())
            .finish()
    }
}

impl<Txn: crate::StorageContext> PersistentTable<Txn> {
    fn try_acquire_write_permit(
        &self,
        id: TxnId,
        range: txn_lock::set::Range<Vec<Value>>,
    ) -> TCResult<txn_lock::semaphore::PermitWrite<txn_lock::set::Range<Vec<Value>>>> {
        self.versions.try_write(&self.semaphore, id, range)
    }

    /// Create in empty caller-delegated storage.
    pub(crate) async fn try_new(
        persistent_dir: DirLock<Txn::File>,
        schema: TableSchema,
    ) -> std::io::Result<Self> {
        let owner = Self::unpublished(persistent_dir, schema).await?;
        owner.finish_creation().await?;
        Ok(owner)
    }

    async fn unpublished(
        persistent_dir: DirLock<Txn::File>,
        schema: TableSchema,
    ) -> std::io::Result<Self> {
        let store = Store::create(persistent_dir)
            .await
            .map_err(std::io::Error::other)?;

        let persistent = TableLock::create(
            schema,
            tc_value::ValueCollator::default(),
            store.base().clone(),
        )
        .await?;

        Ok(Self::from_store(persistent, store, Versions::new()))
    }

    pub(crate) async fn load(
        persistent_dir: DirLock<Txn::File>,
        schema: TableSchema,
    ) -> std::io::Result<Self> {
        let store = Store::load(persistent_dir)
            .await
            .map_err(std::io::Error::other)?;

        let persistent = TableLock::load(
            schema.clone(),
            tc_value::ValueCollator::default(),
            store.base().clone(),
        )?;

        persistent.validate().await?;
        let versions = Versions::load(&store, |storage| {
            let schema = schema.clone();
            // Native validation and counting both carry file-read futures.
            // Keep the recovery callback off the caller's polling stack.
            Box::pin(async move {
                let delta = Delta::load(schema, storage).await?;
                let units = delta.units().await?;
                Ok((delta, units))
            })
        })
        .await
        .map_err(std::io::Error::other)?;

        Ok(Self::from_store(persistent, store, versions))
    }

    fn from_store(
        persistent: TableFile<Txn::File>,
        store: Arc<Store<Txn::File>>,
        versions: Versions<Delta<Txn::File>>,
    ) -> Self {
        let ranges = *persistent.collator();
        Self {
            canonical: Arc::new(persistent),
            store,
            versions,
            semaphore: txn_lock::semaphore::Semaphore::new(ranges),
            txn: PhantomData,
        }
    }

    async fn finish_creation(&self) -> std::io::Result<()> {
        self.store.initialize().await.map_err(std::io::Error::other)
    }

    pub(super) async fn recover<Replay, Replayed>(&self, id: TxnId, replay: Replay) -> TCResult<()>
    where
        Replay: FnOnce() -> Replayed + Send,
        Replayed: std::future::Future<Output = TCResult<()>> + Send,
    {
        self.versions
            .recover(&self.store, &self.semaphore, id, replay)
            .await
    }

    pub fn schema(&self) -> &TableSchema {
        self.canonical.schema()
    }

    pub(crate) async fn from_rows(
        dir: DirLock<Txn::File>,
        schema: TableSchema,
        rows: impl Stream<Item = TCResult<Vec<Value>>> + Send,
        check_inserted: impl Fn(bool) -> TCResult<()> + Send,
    ) -> TCResult<Self> {
        let table = Self::unpublished(dir, schema).await?;
        let schema = table.schema();
        let mut rows = std::pin::pin!(rows);
        while let Some(mut key) = rows.try_next().await? {
            super::schema::normalize_row(&mut key, schema.primary().column_types())?;
            let values = key.split_off(schema.key().len());
            let inserted = upsert(&table.canonical, key, values).await?;
            check_inserted(inserted)?;
        }

        table.finish_creation().await?;
        Ok(table)
    }

    pub async fn upsert_row(&self, txn: &Txn, key: Vec<Value>, values: Vec<Value>) -> TCResult<()> {
        let txn_id = txn.id();
        let key = b_table::Schema::validate_key(self.schema(), key)?;
        let values = b_table::Schema::validate_values(self.schema(), values)?;

        let _permit = self
            .try_acquire_write_permit(txn_id, txn_lock::set::Range::One(Arc::new(key.clone())))?;

        let pending = self.pending_for_key(txn, &key).await?;
        pending.upsert(key, values).await?;

        Ok(())
    }

    pub async fn insert_row(
        &self,
        txn: &Txn,
        key: Vec<Value>,
        values: Vec<Value>,
    ) -> tc_error::TCResult<()> {
        let txn_id = txn.id();
        let key = b_table::Schema::validate_key(self.schema(), key)?;
        let values = b_table::Schema::validate_values(self.schema(), values)?;

        let _permit = self
            .try_acquire_write_permit(txn_id, txn_lock::set::Range::One(Arc::new(key.clone())))?;

        if self.resolve_row(txn_id, &key, true).await?.is_some() {
            return Err(TCError::bad_request(format!(
                "cannot insert Table row: key {key:?} already exists"
            )));
        }

        self.pending_delta_for_txn(txn)
            .await?
            .upsert(key, values)
            .await?;

        Ok(())
    }

    pub async fn delete_row(&self, txn: &Txn, key: Vec<Value>) -> TCResult<()> {
        let txn_id = txn.id();
        let key = b_table::Schema::validate_key(self.schema(), key)?;

        let _permit = self
            .try_acquire_write_permit(txn_id, txn_lock::set::Range::One(Arc::new(key.clone())))?;

        let pending = self.pending_for_key(txn, &key).await?;
        pending.delete_from_inserts(&key).await?;

        Ok(())
    }

    pub async fn read_row(&self, txn_id: TxnId, key: &[Value]) -> TCResult<Option<Row<Value>>> {
        self.versions.check_readable(txn_id)?;
        let key = Arc::new(b_table::Schema::validate_key(self.schema(), key.to_vec())?);
        let _permit = self
            .semaphore
            .read(txn_id, txn_lock::set::Range::One(key.clone()))
            .await?;

        self.resolve_row(txn_id, &key, true).await
    }

    pub async fn contains_row(&self, txn_id: TxnId, key: &[Value]) -> TCResult<bool> {
        Ok(self.read_row(txn_id, key).await?.is_some())
    }

    pub async fn count(&self, txn_id: TxnId) -> TCResult<u64> {
        Ok(self
            .rows(txn_id, Range::default(), &[], false)
            .await?
            .try_count()
            .await?)
    }

    pub async fn is_empty(&self, txn_id: TxnId) -> TCResult<bool> {
        Ok(self
            .rows(txn_id, Range::default(), &[], false)
            .await?
            .try_is_empty()
            .await?)
    }

    /// Construct a permit-bound row stream over the visible state at `txn_id`.
    ///
    /// Asynchronous setup borrows the sort order and acquires the read permit,
    /// snapshot, and native streams. The returned stream owns these resources.
    /// Subsequent rows are produced on demand by polling the returned [`Rows`].
    /// The permit is released on EOF, the first error, or drop.
    ///
    /// If no index supports `range`, the native I/O error is converted to `TCError`.
    pub async fn rows(
        &self,
        txn_id: TxnId,
        range: Range<Id, Value>,
        order: &[Id],
        reverse: bool,
    ) -> TCResult<Rows> {
        let range = self.schema().validate_range(range)?;
        self.rows_in_validated_range(txn_id, range, order, reverse)
            .await
    }

    pub(super) async fn rows_in_validated_range(
        &self,
        txn_id: TxnId,
        range: Range<Id, Value>,
        order: &[Id],
        reverse: bool,
    ) -> TCResult<Rows> {
        let (permit, snapshot) = self
            .versions
            .read_snapshot(&self.semaphore, txn_id, txn_lock::set::Range::All)
            .await?;

        let stream = self.visible_rows(snapshot, range, order, reverse)?;

        Ok(Rows::new(stream, permit))
    }

    /// Create a range + order + reverse view over this table.
    ///
    /// The view is structural — it holds no row data. Row streaming, count,
    /// and containment checks delegate to this table with the view's bounds.
    pub fn slice(
        &self,
        range: Range<Id, Value>,
        order: &[Id],
        reverse: bool,
    ) -> TCResult<Table<Txn>> {
        let range = self.schema().validate_range(range)?;
        Ok(Table::Slice(TableSlice::new(
            self.clone(),
            range,
            order.to_vec(),
            reverse,
        )))
    }

    /// Create an ordered view over this table using the given `columns`.
    ///
    /// Equivalent to `slice(Range::default(), columns, reverse)`.
    pub fn order_by(&self, columns: &[Id], reverse: bool) -> Table<Txn> {
        Table::Slice(TableSlice::new(
            self.clone(),
            Range::default(),
            columns.to_vec(),
            reverse,
        ))
    }

    /// Create a row-cap view that yields at most `n` rows.
    pub fn limit(&self, n: u64) -> Table<Txn> {
        Table::from(self.clone()).limit(n)
    }

    /// Create a column-projection view that yields only `columns`.
    pub fn select(&self, columns: &[Id]) -> tc_error::TCResult<Table<Txn>> {
        Table::from(self.clone()).select(columns)
    }

    /// Update all visible rows in `range` at `txn_id` with the given column
    /// `values`.
    ///
    /// Only value columns may be updated. Changes stream into delegated staging
    /// storage and are applied after the input guards are released. A single
    /// whole-table write permit covers the operation; rows are not collected
    /// in memory.
    pub async fn update(
        &self,
        txn: &Txn,
        range: Range<Id, Value>,
        values: tc_ir::Map<Value>,
    ) -> TCResult<()> {
        let updates = self.schema().validate_updates(values)?;
        self.mutate_rows(txn, range, Some(updates)).await
    }

    /// Stage range deletions under the same reservation as a bulk update.
    pub async fn truncate(&self, txn: &Txn, range: Range<Id, Value>) -> TCResult<()> {
        self.mutate_rows(txn, range, None).await
    }

    async fn mutate_rows(
        &self,
        txn: &Txn,
        range: Range<Id, Value>,
        updates: Option<Vec<(usize, Value)>>,
    ) -> TCResult<()> {
        let range = self.schema().validate_range(range)?;
        let key_len = self.schema().key().len();
        let txn_id = txn.id();
        let _permit = self.try_acquire_write_permit(txn_id, txn_lock::set::Range::All)?;

        let snapshot = self.versions.visible_versions(txn_id)?;
        let staging = self.store.allocate().await?;
        let staged = BTreeLock::create(
            self.schema().primary().clone(),
            ValueCollator::default(),
            staging.dir().clone(),
        )
        .await?;

        {
            let mut tree = staged.write().await;
            let mut visible = self.visible_rows(snapshot, range, &[], false)?;
            while let Some(row) = visible.try_next().await? {
                tree.insert(row.into_vec()).await?;
            }
        }

        // The source scan may have been reading the pending inserts.
        let pending = self.pending_delta_for_txn(txn).await?;
        let mut rows = staged
            .read()
            .await
            .keys(b_tree::Range::<Value>::default())
            .await?;
        while let Some(row) = rows.try_next().await? {
            let mut key = row.into_vec();
            let mut values = key.split_off(key_len);
            pending.preserve_original(&key, || values.clone()).await?;
            if let Some(updates) = &updates {
                for (i, update) in updates {
                    values[*i] = update.clone();
                }

                pending.upsert(key, values).await?;
            } else {
                pending.delete_from_inserts(&key).await?;
            }
        }

        Ok(())
    }

    fn visible_rows(
        &self,
        snapshot: Vec<Arc<Delta<Txn::File>>>,
        range: Range<Id, Value>,
        order: &[Id],
        reverse: bool,
    ) -> RowsResult {
        let collator = self.canonical.row_collator(&range, order, reverse)?;
        let base = scan_rows(&self.canonical, range.clone(), order, reverse);

        let mut visible = Overlay::new(collator, base, |current, incoming, _| {
            *current = incoming;
        });

        // Version leases keep the selected layers live until the streams drop.
        for delta in &snapshot {
            let deletes = scan_rows(&delta.deletes, range.clone(), order, reverse);
            let inserts = scan_rows(&delta.inserts, range.clone(), order, reverse);
            visible.difference(deletes);
            visible.merge(inserts);
        }

        Ok(visible
            .into_stream()
            .map(move |item| {
                let _ = &snapshot;
                item
            })
            .boxed())
    }

    /// Preserve the pre-transaction row once, using the ordinary visibility owner.
    /// An absent baseline needs no marker: a pending insertion identifies later writes.
    async fn pending_for_key(&self, txn: &Txn, key: &[Value]) -> TCResult<Arc<Delta<Txn::File>>> {
        let pending = self.pending_delta_for_txn(txn).await?;
        if pending.is_changed(key).await? {
            return Ok(pending);
        }

        // Preserve the original indexed row only on the first change. Later
        // upserts/deletes edit pending inserts while keeping this baseline marker.
        if let Some(mut row) = self.resolve_row(txn.id(), key, false).await? {
            let values = row.drain(self.schema().key().len()..).collect();
            pending.add_to_deletes(row.into_vec(), values).await?;
        }

        Ok(pending)
    }

    async fn resolve_row(
        &self,
        txn_id: TxnId,
        key: &[Value],
        include_pending: bool,
    ) -> TCResult<Option<Row<Value>>> {
        if let Some(row) = self
            .versions
            .lookup(txn_id, include_pending, |delta| async move {
                delta.lookup(key).await
            })
            .await?
        {
            return Ok(row);
        }

        Ok(self.canonical.get_row(key).await?)
    }

    async fn pending_delta_for_txn(&self, txn: &Txn) -> TCResult<Arc<Delta<Txn::File>>> {
        self.versions
            .pending(txn.id(), || {
                let schema = self.canonical.schema().clone();
                async move {
                    let storage = self.store.allocate().await?;
                    Ok(Delta::create(schema, storage).await?)
                }
            })
            .await
    }
}

impl<F: crate::CollectionFile> NativeDelta for Delta<F> {
    type File = F;

    fn allocation(&self) -> &Arc<Allocation<F>> {
        &self.storage
    }

    async fn units(&self) -> std::io::Result<u64> {
        let inserts = self.inserts.read().await.count(Range::default()).await?;
        let deletes = self.deletes.read().await.count(Range::default()).await?;
        inserts
            .checked_add(deletes)
            .ok_or_else(|| std::io::Error::other("native version size overflow"))
    }
}

impl<Txn: crate::StorageContext> Transact for PersistentTable<Txn> {
    async fn commit(&self, txn_id: TxnId) -> TCResult<()> {
        self.versions
            .commit_durable(&self.store, &self.semaphore, txn_id)
            .await
    }

    async fn rollback(&self, txn_id: &TxnId) -> TCResult<()> {
        self.versions
            .rollback_durable(&self.store, &self.semaphore, txn_id)
            .await
    }

    async fn finalize(&self, txn_id: &TxnId) -> TCResult<()> {
        // The caller serializes cutoffs. Merge immutable native deltas before
        // atomically publishing the new frontier and releasing old reservations.
        self.versions
            .finalize_durable(
                &self.store,
                &self.semaphore,
                *txn_id,
                |older, newer, _complete_prefix| async move {
                    let storage = self.store.allocate().await?;
                    let output = Delta::create(self.schema().clone(), storage).await?;
                    older.apply_to_pending(&output).await?;
                    newer.apply_to_pending(&output).await?;
                    let units = output.units().await?;
                    Ok((output, Some(units)))
                },
            )
            .await
    }
}

impl<Txn: crate::StorageContext> crate::Restore for PersistentTable<Txn> {
    type Txn = Txn;

    /// Restore through a staged indexed-row delta; see [`crate::Restore`].
    async fn restore(&self, txn: &Txn, source: &Self) -> tc_error::TCResult<()> {
        let id = txn.id();
        self.versions.check_writable(id)?;
        if Arc::ptr_eq(&self.canonical, &source.canonical) {
            return Ok(());
        }

        if !self.schema().same_semantics(source.schema()) {
            return Err(TCError::bad_request("Table restoration schema mismatch"));
        }

        let _permit = self.try_acquire_write_permit(id, txn_lock::set::Range::All)?;

        let base = self.versions.committed_versions(id)?;

        // Build a complete replacement relative to committed state. Excluding
        // the old pending delta lets publication replace it instead of composing
        // the restored rows with earlier writes in this transaction.

        let (source_permit, source_snapshot) =
            source
                .versions
                .try_read_snapshot(&source.semaphore, id, txn_lock::set::Range::All)?;

        let stream = source.visible_rows(source_snapshot, Range::default(), &[], false)?;

        let mut rows = Rows::new(stream, source_permit);
        let storage = self.store.allocate().await?;
        let delta = Delta::create(self.schema().clone(), storage).await?;
        let key_len = self.schema().key().len();
        let mut baseline = self.visible_rows(base, Range::default(), &[], false)?;

        while let Some(row) = baseline.try_next().await? {
            let mut key = row.into_vec();
            let values = key.split_off(key_len);
            delta.add_to_deletes(key, values).await?;
        }

        drop(baseline);

        while let Some(row) = rows.try_next().await? {
            let mut key = row.into_vec();
            let values = key.split_off(key_len);
            delta.upsert(key, values).await?;
        }

        drop(rows);
        // Publish only after both input streams have released their native guards.
        // A decision made during staging must still reject this replacement.
        self.versions.replace_pending(id, delta, |_| Ok(()))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/table/failure.rs"]
mod failure_tests;

//! Transactional Table implementation split by concern:
//! - `schema`: table schema validation, key/column encoding, and index definitions.
//! - `file`: runtime behavior, transaction state, and query/mutation logic.
//! - `stream`: permit-bound row stream with lazy limits and validated projections.
//! - `view`: lazy view structs (`TableSlice`, `Limited`, `Selection`).
//! - `route`: Table-owned route handlers and selector parsing.
//! - `tests`: behavioral regression coverage for transactional visibility semantics.
mod codec;
mod file;
mod route;
pub(crate) mod schema;
mod stream;
mod view;

pub use b_table::{ColumnRange, Range, Row};
use tc_error::{TCError, TCResult};
use tc_ir::{Id, Map, Transact, TxnId};
use tc_value::Value;

pub use file::PersistentTable;
pub use schema::{Column, TableIndexSchema, TableSchema};
pub use stream::Rows;
use view::{Limited, Selection, TableSlice};

/// A relational database table, or a view of one.
///
/// Views recursively delegate to their source while retaining read-only access.
#[derive(Clone)]
pub enum Table<Txn: crate::StorageContext> {
    File(PersistentTable<Txn>),
    Slice(TableSlice<Txn>),
    Limited(Limited<Txn>),
    Selection(Selection<Txn>),
}

impl<Txn: crate::StorageContext> std::fmt::Debug for Table<Txn> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table")
            .field("schema", self.schema())
            .finish()
    }
}

impl<Txn: crate::StorageContext> From<PersistentTable<Txn>> for Table<Txn> {
    fn from(table: PersistentTable<Txn>) -> Self {
        Self::File(table)
    }
}

impl<Txn: crate::StorageContext> Table<Txn> {
    pub fn is_persistent(&self) -> bool {
        matches!(self, Self::File(_))
    }

    /// Return an alias with read access only, including for a full-table read.
    pub(crate) fn read_view(&self) -> Self {
        match self {
            Self::File(table) => table.order_by(&[], false),
            _ => self.clone(),
        }
    }

    fn persistent(&self) -> TCResult<&PersistentTable<Txn>> {
        match self {
            Self::File(table) => Ok(table),
            _ => Err(TCError::bad_request("cannot mutate a read-only Table view")),
        }
    }

    /// Complete accepted recovery work on an exclusively owned, unpublished value.
    /// A durable decision skips the callback; otherwise it runs once before commit.
    pub(crate) async fn recover<Replay, Replayed>(
        &self,
        id: TxnId,
        replay: Replay,
    ) -> tc_error::TCResult<()>
    where
        Replay: FnOnce() -> Replayed + Send,
        Replayed: std::future::Future<Output = tc_error::TCResult<()>> + Send,
    {
        self.persistent()?.recover(id, replay).await
    }

    pub fn schema(&self) -> &TableSchema {
        match self {
            Self::File(t) => t.schema(),
            Self::Slice(t) => t.schema(),
            Self::Limited(t) => t.schema(),
            Self::Selection(t) => t.schema(),
        }
    }

    /// Acquire a transaction-consistent guarded stream for this Table value.
    pub async fn rows(&self, id: TxnId) -> TCResult<Rows> {
        match self {
            Self::File(table) => table.rows(id, Range::default(), &[], false).await,
            Self::Slice(view) => view.rows(id).await,
            Self::Limited(view) => view.rows(id).await,
            Self::Selection(view) => view.rows(id).await,
        }
    }

    pub fn order_by(&self, columns: &[Id], reverse: bool) -> TCResult<Self> {
        self.slice(Range::default(), columns, reverse)
    }

    async fn read_row(&self, txn_id: TxnId, key: &[Value]) -> TCResult<Option<Row<Value>>> {
        match self {
            Self::File(table) => table.read_row(txn_id, key).await,
            Self::Slice(table) => table.read_row(txn_id, key).await,
            _ => Err(TCError::bad_request(
                "cannot read a row from this Table view",
            )),
        }
    }

    async fn contains_row(&self, txn_id: TxnId, key: &[Value]) -> TCResult<bool> {
        Ok(self.read_row(txn_id, key).await?.is_some())
    }

    pub async fn count(&self, id: TxnId) -> TCResult<u64> {
        Ok(self.rows(id).await?.try_count().await?)
    }

    pub async fn is_empty(&self, id: TxnId) -> TCResult<bool> {
        Ok(self.rows(id).await?.try_is_empty().await?)
    }

    pub(crate) async fn upsert_row(
        &self,
        txn: &Txn,
        key: Vec<Value>,
        values: Vec<Value>,
    ) -> TCResult<()> {
        self.persistent()?.upsert_row(txn, key, values).await
    }

    pub(crate) async fn insert_row(
        &self,
        txn: &Txn,
        key: Vec<Value>,
        values: Vec<Value>,
    ) -> TCResult<()> {
        self.persistent()?.insert_row(txn, key, values).await
    }

    async fn delete_row(&self, txn: &Txn, key: Vec<Value>) -> TCResult<()> {
        self.persistent()?.delete_row(txn, key).await
    }

    async fn truncate(&self, txn: &Txn, range: Range<Id, Value>) -> TCResult<()> {
        self.persistent()?.truncate(txn, range).await
    }

    async fn update(&self, txn: &Txn, range: Range<Id, Value>, values: Map<Value>) -> TCResult<()> {
        self.persistent()?.update(txn, range, values).await
    }
}

impl<Txn: crate::StorageContext> Transact for Table<Txn> {
    async fn commit(&self, txn_id: TxnId) -> TCResult<()> {
        Transact::commit(self.persistent()?, txn_id).await
    }

    async fn rollback(&self, txn_id: &TxnId) -> TCResult<()> {
        self.persistent()?.rollback(txn_id).await
    }

    async fn finalize(&self, txn_id: &TxnId) -> TCResult<()> {
        self.persistent()?.finalize(txn_id).await
    }
}

impl<Txn: crate::StorageContext> crate::Restore for Table<Txn> {
    type Txn = Txn;

    async fn restore(&self, txn: &Txn, source: &Self) -> tc_error::TCResult<()> {
        self.persistent()?.restore(txn, source.persistent()?).await
    }
}

#[cfg(test)]
#[path = "../../tests/unit/table/tests.rs"]
mod tests;

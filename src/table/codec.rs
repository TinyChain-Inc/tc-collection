use destream::de;
use futures::{Stream, TryStreamExt};
use tc_error::{TCError, TCResult};
use tc_value::Value;

use super::{PersistentTable, Table, TableSchema};
use crate::decode::Rows;

impl<Txn: crate::StorageContext> de::FromStream for Table<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let (schema, rows) = Rows::open::<Value, _>(decoder).await?;
        Self::from_rows(&txn, schema, rows.into_values(decoder))
            .await
            .map_err(de::Error::custom)
    }
}

impl<Txn: crate::StorageContext> Table<Txn> {
    /// Construct a fresh Table from its logical schema and rows.
    pub(crate) async fn from_rows(
        txn: &Txn,
        schema: Value,
        rows: impl Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        let schema = TableSchema::try_from(schema)?;
        let table =
            PersistentTable::unpublished(txn.subcontext_unique().context().await?, schema).await?;

        let mut rows = std::pin::pin!(rows);
        while let Some(row) = rows.try_next().await? {
            let Value::Tuple(mut row) = row else {
                return Err(TCError::bad_request("table row must be a tuple"));
            };

            super::schema::normalize_row(&mut row, table.schema().primary().column_types())?;
            table.load_literal_row(row).await?;
        }

        table.finish_creation().await?;
        Ok(Table::File(table))
    }
}

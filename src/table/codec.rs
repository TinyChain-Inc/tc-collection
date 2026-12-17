use destream::de;
use futures::{Stream, StreamExt};
use tc_error::{TCError, TCResult};
use tc_value::Value;

use super::{PersistentTable, Table, TableSchema};
use crate::decode::Rows;

impl<Txn: crate::StorageContext> Table<Txn> {
    pub(crate) async fn from_values(
        txn: &Txn,
        schema: Value,
        rows: impl Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        let schema = TableSchema::try_from(schema)?;
        let rows = rows.map(|row| match row? {
            Value::Tuple(fields) => Ok(fields),
            _ => Err(TCError::bad_request("table row must be a tuple")),
        });

        PersistentTable::from_rows(txn.create_dir().await?, schema, rows, |_| Ok(()))
            .await
            .map(Self::File)
    }
}

impl<Txn: crate::StorageContext> de::FromStream for Table<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let (schema, rows) = Rows::open::<Value, _>(decoder).await?;
        Self::from_values(&txn, schema, rows.into_values(decoder))
            .await
            .map_err(de::Error::custom)
    }
}

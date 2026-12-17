use destream::de;
use futures::{Stream, StreamExt};
use tc_error::TCResult;
use tc_value::Value;

use super::{BTree, BTreeColumnSchema, BTreeSchema};
use crate::decode::Rows;

impl<Txn: crate::StorageContext> BTree<Txn> {
    pub(crate) async fn from_values(
        txn: &Txn,
        schema: BTreeSchema,
        rows: impl Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        let width = schema.columns().len();
        let keys = rows.map(move |row| row.map(|row| super::schema::key_fields(row, width, false)));

        Self::from_rows(txn.create_dir().await?, schema, keys, |_| Ok(())).await
    }
}

impl<Txn: crate::StorageContext> de::FromStream for BTree<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let (schema, rows) = Rows::open::<Vec<BTreeColumnSchema>, _>(decoder).await?;
        let schema = BTreeSchema::try_from(schema).map_err(de::Error::custom)?;
        Self::from_values(&txn, schema, rows.into_values(decoder))
            .await
            .map_err(de::Error::custom)
    }
}

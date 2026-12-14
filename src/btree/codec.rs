use destream::de;
use futures::{Stream, TryStreamExt};
use tc_error::{TCError, TCResult};
use tc_value::Value;

use crate::decode::Rows;
use super::{BTree, BTreeColumnSchema, BTreeSchema, file::BTreeBase};

impl<Txn: crate::StorageContext> de::FromStream for BTree<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let (schema, rows) = Rows::open::<Vec<BTreeColumnSchema>, _>(decoder).await?;
        let schema = BTreeSchema::try_from(schema).map_err(de::Error::custom)?;
        Self::from_rows(&txn, schema, rows.into_values(decoder))
            .await
            .map_err(de::Error::custom)
    }
}

impl<Txn: crate::StorageContext> BTree<Txn> {
    /// Construct a fresh BTree from semantic key values.
    pub(crate) async fn from_rows(
        txn: &Txn,
        schema: BTreeSchema,
        rows: impl Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        let tree = BTreeBase::unpublished(txn.subcontext_unique().context().await?, schema).await?;
        let mut rows = std::pin::pin!(rows);
        while let Some(value) = rows.try_next().await? {
            tree.load_literal_row(value).await.map_err(TCError::from)?;
        }

        tree.finish_creation().await?;
        Ok(Self::File(tree))
    }
}

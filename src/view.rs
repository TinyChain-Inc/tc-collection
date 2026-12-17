use futures::{StreamExt, stream::BoxStream};
use tc_error::{TCError, TCResult};
use tc_ir::IntoView;
use tc_value::Value;

use crate::{
    Collection,
    btree::{BTree, BTreeSchema},
    table::{Table, TableSchema},
    tensor::TensorView,
};

mod encode;

/// A fresh, transaction-consistent view of a collection's schema and logical rows.
pub struct RowView<S> {
    schema: S,
    rows: BoxStream<'static, TCResult<Value>>,
}

impl<S> RowView<S> {
    /// Consume the view, retaining its read reservation in the row stream.
    pub fn into_parts(self) -> (S, BoxStream<'static, TCResult<Value>>) {
        (self.schema, self.rows)
    }
}

/// The terminal view of a collection. Route execution returns `Collection`, not this type.
pub enum CollectionView {
    BTree(RowView<BTreeSchema>),
    Table(RowView<TableSchema>),
    Tensor(TensorView),
}

impl<Txn: crate::StorageContext> Collection<Txn> {
    /// Iterate BTree elements or Table primary keys in view order. The source
    /// remains reserved for reading until completion, failure, or cancellation.
    pub async fn into_items(self, txn: Txn) -> TCResult<BoxStream<'static, TCResult<Value>>> {
        match self {
            Self::BTree(tree) => tree.items(txn).await,
            Self::Table(table) => {
                let width = table.schema().key().len();
                let rows = table
                    .rows(txn.id())
                    .await
                    .map_err(|err| txn.storage_error(err))?;

                Ok(rows
                    .map(move |row| {
                        let mut key = row.map_err(|err| txn.storage_error(err.into()))?;
                        key.truncate(width);
                        Ok(Value::Tuple(key.into_vec()))
                    })
                    .boxed())
            }
            Self::Tensor(_) => Err(TCError::bad_request("cannot iterate a Tensor in for_each")),
        }
    }
}

impl<Txn> IntoView for Collection<Txn>
where
    Txn: crate::StorageContext + 'static,
{
    type Txn = Txn;
    type View = CollectionView;

    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        match self {
            Collection::BTree(view) => Ok(CollectionView::BTree((*view).into_view(txn).await?)),
            Collection::Table(table) => Ok(CollectionView::Table((*table).into_view(txn).await?)),
            Collection::Tensor(tensor) => Ok(CollectionView::Tensor(tensor.into_view(txn).await?)),
        }
    }
}

impl<Txn: crate::StorageContext> BTree<Txn> {
    async fn items(&self, txn: Txn) -> TCResult<BoxStream<'static, TCResult<Value>>> {
        let unary = self.schema().columns().len() == 1;
        let keys = self
            .keys(txn.id())
            .await
            .map_err(|error| txn.storage_error(error))?;

        Ok(keys
            .map_stream(|stream| {
                stream
                    .map(move |row| {
                        row.map(|mut key| {
                            if unary {
                                key.pop().expect("validated unary BTree row")
                            } else {
                                Value::Tuple(key)
                            }
                        })
                        .map_err(|error| txn.storage_error(error))
                    })
                    .boxed()
            })
            .boxed())
    }
}

impl<Txn: crate::StorageContext> IntoView for BTree<Txn> {
    type Txn = Txn;
    type View = RowView<BTreeSchema>;

    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        let schema = self.schema().clone();
        let rows = self.items(txn).await?;
        Ok(RowView { schema, rows })
    }
}

impl<Txn: crate::StorageContext> IntoView for Table<Txn> {
    type Txn = Txn;
    type View = RowView<TableSchema>;

    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        let schema = self.schema().clone();
        let rows = self
            .rows(txn.id())
            .await
            .map_err(|error| txn.storage_error(error))?
            .map(move |row| {
                row.map(|row| Value::Tuple(row.into_vec()))
                    .map_err(TCError::from)
                    .map_err(|error| txn.storage_error(error))
            })
            .boxed();

        Ok(RowView { schema, rows })
    }
}

#[cfg(test)]
#[path = "../tests/unit/view.rs"]
mod tests;

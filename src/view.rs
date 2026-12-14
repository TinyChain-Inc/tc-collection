use futures::{StreamExt, stream::BoxStream};
use tc_error::{TCError, TCResult};
use tc_ir::IntoView;
use tc_value::Value;

use crate::{
    Collection,
    btree::{BTree, BTreeSchema},
    table::{Table, TableSchema},
    tensor::TensorView as NativeTensorView,
};

mod encode;

/// A fresh, transaction-consistent view of a collection's schema and logical rows.
pub struct RowView<S> {
    schema: S,
    rows: BoxStream<'static, TCResult<Value>>,
}

impl<S> RowView<S> {
    /// Stream the logical rows while retaining the view's read guards.
    pub fn into_rows(self) -> BoxStream<'static, TCResult<Value>> {
        self.rows
    }
}

/// The terminal view of a collection. Route execution returns `Collection`, not this type.
pub enum CollectionView {
    BTree(RowView<BTreeSchema>),
    Table(RowView<TableSchema>),
    Tensor(NativeTensorView),
}

impl CollectionView {
    /// Stream BTree or Table rows with the Table's primary-key width, if present.
    pub fn into_rows(self) -> TCResult<(Option<usize>, BoxStream<'static, TCResult<Value>>)> {
        match self {
            Self::BTree(view) => Ok((None, view.into_rows())),
            Self::Table(view) => Ok((Some(view.schema.key().len()), view.into_rows())),
            Self::Tensor(_) => Err(TCError::bad_request("expected a BTree or Table result")),
        }
    }

    /// Open the logical elements of a Tensor view.
    pub fn into_tensor(
        self,
        check: impl Fn() -> TCResult<()> + Send + 'static,
    ) -> TCResult<crate::TensorItems> {
        match self {
            Self::Tensor(view) => Ok(view.into_elements(check)),
            _ => Err(TCError::bad_request("expected a Tensor result")),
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

impl<Txn: crate::StorageContext> IntoView for BTree<Txn> {
    type Txn = Txn;

    type View = RowView<BTreeSchema>;

    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        let schema = self.schema().clone();
        let unary = schema.columns().len() == 1;
        let keys = self
            .keys(txn.id())
            .await
            .map_err(|error| txn.storage_error(error))?;

        let rows = keys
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
            .boxed();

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

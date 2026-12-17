//! Transaction-consistent Tensor streams for native reading and encoding.

use destream::en;
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use tc_error::TCResult;
use tc_ir::IntoView;

use super::{
    Schema, TensorItems, tensor_size,
    wire::{Contents, DenseBlocks},
};
use crate::{
    StorageContext,
    tensor::{SparseElements, Tensor, TensorSchema},
};

pub struct TensorView {
    schema: Schema,
    contents: Contents<'static, SparseElements>,
}

impl<Txn: StorageContext> IntoView for Tensor<Txn> {
    type Txn = Txn;

    type View = TensorView;

    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        let shape = self.shape();
        let axis = TensorSchema::validate_geometry(shape, self.layout())?;
        tensor_size(shape)?;
        let schema = Schema::new(self.number_type(), shape.to_vec(), axis);

        let contents = if schema.axis.is_some() {
            Contents::Sparse(
                self.sparse_elements(txn.id())
                    .await
                    .map_err(|error| txn.storage_error(error))?
                    .map_err(move |error| txn.storage_error(error))
                    .boxed(),
            )
        } else {
            let blocks = dispatch!(&self, tensor => {
                let expression = tensor.expression(txn.id()).await
                    .map_err(|error| txn.storage_error(error))?;

                let blocks = expression.into_blocks()
                    .map_err(|error| txn.storage_error(error.into()))?;

                DenseBlocks::from(blocks.map_err(move |error| txn.storage_error(error.into())).boxed())
            });

            Contents::Dense(blocks)
        };

        Ok(TensorView { schema, contents })
    }
}

impl<'en> en::IntoStream<'en> for TensorView {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        (self.schema, self.contents).into_stream(encoder)
    }
}

impl TensorView {
    /// Open a cursor over the logical elements of this view.
    /// Check the caller's scope between source items, including within a grouped read.
    pub fn into_elements(self, check: impl Fn() -> TCResult<()> + Send + 'static) -> TensorItems {
        let Schema { dtype, shape, axis } = self.schema;
        match self.contents {
            Contents::Dense(blocks) => TensorItems::dense(
                dtype,
                shape,
                checked_elements(blocks.into_elements(), check),
            ),
            Contents::Sparse(entries) => TensorItems::sparse(
                dtype,
                shape,
                axis.expect("sparse view"),
                checked_elements(entries, check),
            ),
        }
    }
}

fn checked_elements<T: Send + 'static>(
    rows: BoxStream<'static, TCResult<T>>,
    check: impl Fn() -> TCResult<()> + Send + 'static,
) -> BoxStream<'static, TCResult<T>> {
    futures::stream::try_unfold((rows, check), |(mut rows, check)| async move {
        check()?;
        let row = rows.try_next().await?;
        check()?;
        Ok(row.map(|row| (row, (rows, check))))
    })
    .boxed()
}

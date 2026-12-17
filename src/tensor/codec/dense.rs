use std::sync::Arc;

use destream::en::{self, EncodeMap};
use futures::{Stream, StreamExt, stream, stream::BoxStream};
use number_general::Number;
use tc_error::TCResult;
use tc_value::{NumberType, class::NativeClass};

use super::{Schema, TensorItem, TensorItems, wire};
use crate::{StorageContext, TensorType, tensor::Tensor};

/// Bounded dense data yielded by collection iteration.
#[derive(Clone, Hash, PartialEq)]
pub struct DenseBlock(Arc<Data>);

#[derive(Hash, PartialEq)]
struct Data {
    dtype: NumberType,
    shape: Vec<u64>,
    values: Vec<Number>,
}

impl DenseBlock {
    pub(super) fn new(dtype: NumberType, shape: Vec<u64>, values: Vec<Number>) -> Self {
        Self(Arc::new(Data {
            dtype,
            shape,
            values,
        }))
    }

    pub fn dtype(&self) -> NumberType {
        self.0.dtype
    }

    pub fn shape(&self) -> &[u64] {
        &self.0.shape
    }

    pub fn get(&self, index: usize) -> Option<Number> {
        self.0.values.get(index).copied()
    }

    pub fn retained_bytes(&self) -> usize {
        metadata_bytes(self.shape().len())
            .saturating_add(std::mem::size_of_val(self.0.values.as_slice()))
    }

    fn values(self) -> impl Stream<Item = TCResult<Number>> + Send + Unpin {
        stream::iter(0..self.0.values.len()).map(move |i| Ok(self.0.values[i]))
    }

    pub fn items(self, limit: usize) -> TCResult<BoxStream<'static, TCResult<TensorItem>>> {
        TensorItems::dense(self.dtype(), self.shape().to_vec(), self.values().boxed())
            .into_items(None, limit)
            .map_err(|failure| failure.0)
    }

    pub async fn into_tensor<Txn: StorageContext>(self, txn: &Txn) -> TCResult<Tensor<Txn>> {
        Tensor::from_dense(txn, self.dtype(), self.shape().into(), self.values()).await
    }
}

pub(super) fn metadata_bytes(rank: usize) -> usize {
    size_of::<Data>() + size_of::<u64>() * rank
}

impl<'en> en::IntoStream<'en> for DenseBlock {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let schema = Schema::new(self.dtype(), self.shape().to_vec(), None);
        let blocks = wire::DenseBlocks::from_values(self.dtype(), self.values())
            .map_err(en::Error::custom)?;
        let mut map = encoder.encode_map(Some(1))?;
        map.encode_entry(TensorType.path(), (schema, blocks))?;
        map.end()
    }
}

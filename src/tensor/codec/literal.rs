use std::sync::Arc;

use destream::{
    de,
    en::{self, EncodeMap},
};
use futures::{Stream, StreamExt, stream, stream::BoxStream};
use number_general::Number;
use tc_error::TCResult;
use tc_value::{NumberType, class::NativeClass};

use crate::TensorType;
use super::{
    Schema, TensorItem, TensorItems, cast_dense, sparse_axis, sparse_value, take_dense, tensor_size,
    validate_dtype, wire,
};

type Entry = (Vec<u64>, Number);

/// An immutable Tensor literal with validated logical contents and no storage ownership.
#[derive(Clone, Hash, PartialEq)]
pub struct TensorLiteral(Arc<Data>);

#[derive(Hash, PartialEq)]
struct Data {
    dtype: NumberType,
    shape: Vec<u64>,
    contents: Contents,
}

#[derive(Hash, PartialEq)]
enum Contents {
    Dense(Vec<Number>),
    Sparse { axis: usize, entries: Vec<Entry> },
}

impl TensorLiteral {
    fn new(dtype: NumberType, shape: Vec<u64>, contents: Contents) -> Self {
        Self(Arc::new(Data {
            dtype,
            shape,
            contents,
        }))
    }

    pub fn dense<E: de::Error>(
        dtype: NumberType,
        shape: Vec<u64>,
        values: impl IntoIterator<Item = Result<Number, E>>,
        mut admit: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<Self, E> {
        validate_dtype(dtype).map_err(E::custom)?;
        let mut remaining = tensor_size(&shape).map_err(E::custom)?;
        let len = usize::try_from(remaining).map_err(E::custom)?;
        let bytes = len
            .checked_mul(size_of::<Number>())
            .and_then(|bytes| bytes.checked_add(metadata_bytes(shape.len())))
            .ok_or_else(|| E::custom("dense Tensor byte size overflow"))?;

        admit(bytes)?;
        let mut dense = Vec::new();
        dense.try_reserve_exact(len).map_err(E::custom)?;
        for value in values {
            take_dense(&mut remaining).map_err(E::custom)?;
            let value = cast_dense(dtype, value?).map_err(E::custom)?;
            dense.push(value);
        }

        if remaining != 0 {
            return Err(E::custom("incomplete dense Tensor contents"));
        }

        Ok(Self::from_dense_parts(dtype, shape, dense))
    }

    pub(super) fn from_dense_parts(
        dtype: NumberType,
        shape: Vec<u64>,
        values: Vec<Number>,
    ) -> Self {
        Self::new(dtype, shape, Contents::Dense(values))
    }

    pub fn sparse<E: de::Error>(
        dtype: NumberType,
        shape: Vec<u64>,
        axis: Option<usize>,
        entries: impl IntoIterator<Item = Result<(Vec<u64>, Number), E>>,
        mut admit: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<Self, E> {
        validate_dtype(dtype).map_err(E::custom)?;
        tensor_size(&shape).map_err(E::custom)?;
        let axis = sparse_axis(&shape, axis).map_err(E::custom)?;
        admit(metadata_bytes(shape.len()))?;
        let mut sparse = Vec::<Entry>::new();
        for entry in entries {
            let (coord, value) = entry?;
            let previous = sparse.last().map(|(coord, _)| coord.as_slice());
            let value = sparse_value(dtype, &shape, previous, &coord, value).map_err(E::custom)?;
            admit(entry_bytes(coord.len()))?;
            sparse.push((coord, value));
        }

        Ok(Self::new(
            dtype,
            shape,
            Contents::Sparse {
                axis,
                entries: sparse,
            },
        ))
    }

    pub fn dtype(&self) -> NumberType {
        self.0.dtype
    }

    pub fn shape(&self) -> &[u64] {
        &self.0.shape
    }

    pub fn is_sparse(&self) -> bool {
        self.sparse_axis().is_some()
    }

    pub fn sparse_axis(&self) -> Option<usize> {
        match &self.0.contents {
            Contents::Dense(_) => None,
            Contents::Sparse { axis, .. } => Some(*axis),
        }
    }

    pub fn len(&self) -> usize {
        match &self.0.contents {
            Contents::Dense(values) => values.len(),
            Contents::Sparse { entries, .. } => entries.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn row(&self, index: usize) -> Option<(Option<&[u64]>, Number)> {
        match &self.0.contents {
            Contents::Dense(values) => values.get(index).map(|value| (None, *value)),
            Contents::Sparse { entries, .. } => entries
                .get(index)
                .map(|(coord, value)| (Some(coord.as_slice()), *value)),
        }
    }

    pub fn retained_bytes(&self) -> usize {
        let row_bytes = if self.is_sparse() {
            entry_bytes(self.shape().len())
        } else {
            size_of::<Number>()
        };

        metadata_bytes(self.shape().len()).saturating_add(self.len().saturating_mul(row_bytes))
    }

    fn values(self) -> impl Stream<Item = Number> + Send + Unpin {
        stream::iter(0..self.len()).map(move |i| self.row(i).expect("validated Tensor row index").1)
    }

    fn entries(self) -> impl Stream<Item = Entry> + Send + Unpin {
        stream::iter(0..self.len()).map(move |i| {
            let (coord, value) = self.row(i).expect("validated Tensor row index");
            (coord.expect("sparse Tensor entry").to_vec(), value)
        })
    }

    pub fn items(
        self,
        keys_only: Option<bool>,
        limit: usize,
    ) -> TCResult<BoxStream<'static, TCResult<TensorItem>>> {
        let dtype = self.dtype();
        let shape = self.shape().to_vec();
        let items = match self.sparse_axis() {
            Some(axis) => TensorItems::sparse(dtype, shape, axis, self.entries().map(Ok).boxed()),
            None => TensorItems::dense(dtype, shape, self.values().map(Ok).boxed()),
        };

        items.into_items(keys_only, limit)
    }

    pub async fn into_tensor<Txn: crate::StorageContext>(
        self,
        txn: &Txn,
    ) -> TCResult<crate::tensor::Tensor<Txn>> {
        use crate::tensor::Tensor;

        let dtype = self.dtype();
        let shape = self.shape().into();
        if let Some(axis) = self.sparse_axis() {
            Tensor::from_sparse(txn, dtype, shape, axis, self.entries().map(Ok)).await
        } else {
            Tensor::from_dense(txn, dtype, shape, self.values().map(Ok)).await
        }
    }
}

pub(super) fn metadata_bytes(rank: usize) -> usize {
    size_of::<Data>() + size_of::<u64>() * rank
}

fn entry_bytes(rank: usize) -> usize {
    size_of::<Entry>() + size_of::<u64>() * rank
}

impl<'en> en::IntoStream<'en> for TensorLiteral {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let dtype = self.dtype();
        let shape = self.shape().to_vec();
        let axis = self.sparse_axis();
        let contents = if axis.is_some() {
            wire::Contents::Sparse(self.entries().map(Ok))
        } else {
            let blocks = wire::DenseBlocks::literal(self).map_err(en::Error::custom)?;
            wire::Contents::Dense(blocks)
        };

        let schema = Schema::new(dtype, shape, axis);
        let mut map = encoder.encode_map(Some(1))?;
        map.encode_entry(TensorType.path().to_string(), (schema, contents))?;
        map.end()
    }
}

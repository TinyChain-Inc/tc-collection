//! Assemble one logical Tensor slice or sparse block at a time.

use futures::{StreamExt, TryStreamExt, stream, stream::BoxStream};
use number_general::{Number, NumberClass};
use tc_error::{Pressure, PressureReason, TCError, TCResult};
use tc_value::NumberType;

use super::super::SparseElements;
use super::{DenseBlock, dense::metadata_bytes, tensor_size};

pub enum TensorItem {
    Scalar(Number),
    Entry(Vec<u64>, Number),
    Dense(DenseBlock),
    Sparse(Vec<u64>, Option<DenseBlock>),
}

/// A validated Tensor source that can stream elements or group them into items.
pub struct TensorItems {
    dtype: NumberType,
    shape: Vec<u64>,
    source: Source,
}

enum Source {
    Dense(BoxStream<'static, TCResult<Number>>),
    Sparse(usize, SparseElements),
}

impl TensorItems {
    pub(super) fn dense(
        dtype: NumberType,
        shape: Vec<u64>,
        values: BoxStream<'static, TCResult<Number>>,
    ) -> Self {
        Self {
            dtype,
            shape,
            source: Source::Dense(values),
        }
    }

    pub(super) fn sparse(
        dtype: NumberType,
        shape: Vec<u64>,
        axis: usize,
        entries: SparseElements,
    ) -> Self {
        Self {
            dtype,
            shape,
            source: Source::Sparse(axis, entries),
        }
    }

    /// Validate a request to group elements using the retained Tensor dimensions and layout.
    pub fn validate_iteration(
        shape: &[u64],
        axis: Option<usize>,
        keys_only: Option<bool>,
    ) -> TCResult<()> {
        if shape.is_empty() {
            return Err(TCError::bad_request("rank-zero Tensor is not iterable"));
        }

        if keys_only.is_some() && axis.is_none() {
            return Err(TCError::bad_request("expected a sparse Tensor"));
        }

        Ok(())
    }

    /// Stream numbers or full-coordinate entries.
    pub fn into_elements(self) -> BoxStream<'static, TCResult<TensorItem>> {
        match self.source {
            Source::Dense(values) => values.map_ok(TensorItem::Scalar).boxed(),
            Source::Sparse(_, entries) => entries
                .map_ok(|(coord, value)| TensorItem::Entry(coord, value))
                .boxed(),
        }
    }

    /// Stream dense slices, sparse keys, or sparse key–block pairs.
    ///
    /// The stream retains partial items across polls and releases its source on drop.
    /// Invalid iteration requests return the source so it can be used again.
    pub fn into_items(
        self,
        keys_only: Option<bool>,
        limit: usize,
    ) -> Result<BoxStream<'static, TCResult<TensorItem>>, Box<(TCError, Self)>> {
        let axis = match &self.source {
            Source::Dense(_) => None,
            Source::Sparse(axis, _) => Some(*axis),
        };

        if let Err(error) = Self::validate_iteration(&self.shape, axis, keys_only) {
            return Err(Box::new((error, self)));
        }

        let Self {
            dtype,
            mut shape,
            source,
        } = self;
        Ok(match source {
            Source::Dense(values) if shape.len() == 1 => values.map_ok(TensorItem::Scalar).boxed(),
            Source::Dense(values) => dense_slices(values, shape.split_off(1), dtype, limit),
            Source::Sparse(axis, entries) if keys_only.unwrap_or(true) => {
                sparse_keys(entries, axis + 1)
            }
            Source::Sparse(axis, entries) => {
                sparse_blocks(entries, axis + 1, shape.split_off(axis + 1), dtype, limit)
            }
        })
    }
}

fn dense_slices(
    values: BoxStream<'static, TCResult<Number>>,
    shape: Vec<u64>,
    dtype: NumberType,
    limit: usize,
) -> BoxStream<'static, TCResult<TensorItem>> {
    stream::try_unfold((values, shape), move |(mut values, shape)| async move {
        let Some(first) = values.try_next().await? else {
            return Ok(None);
        };

        let (mut slice, count) = allocate(&shape, limit)?;
        slice.push(first);
        while slice.len() < count {
            let value = values
                .try_next()
                .await?
                .ok_or_else(|| TCError::bad_request("incomplete Tensor slice"))?;

            slice.push(value);
        }

        let slice = DenseBlock::new(dtype, shape.clone(), slice);
        Ok(Some((TensorItem::Dense(slice), (values, shape))))
    })
    .boxed()
}

fn sparse_keys(entries: SparseElements, prefix: usize) -> BoxStream<'static, TCResult<TensorItem>> {
    stream::try_unfold(
        (entries, Vec::new()),
        move |(mut entries, mut previous)| async move {
            while let Some((mut coord, _)) = entries.try_next().await? {
                coord.truncate(prefix);
                if coord != previous {
                    previous.clone_from(&coord);
                    return Ok(Some((TensorItem::Sparse(coord, None), (entries, previous))));
                }
            }

            Ok(None)
        },
    )
    .boxed()
}

fn sparse_blocks(
    entries: SparseElements,
    prefix: usize,
    shape: Vec<u64>,
    dtype: NumberType,
    limit: usize,
) -> BoxStream<'static, TCResult<TensorItem>> {
    stream::try_unfold(
        (entries.fuse(), shape, None),
        move |(mut entries, shape, lookahead)| async move {
            let (coord, value) = match lookahead {
                Some(entry) => entry,
                None => match entries.try_next().await? {
                    Some(entry) => entry,
                    None => return Ok(None),
                },
            };

            let (key, suffix) = coord.split_at(prefix);
            let (mut block, count) = allocate(&shape, limit)?;
            block.resize(count, dtype.zero());
            block[offset(suffix, &shape)?] = value;

            let mut lookahead = None;
            while let Some((coord, value)) = entries.try_next().await? {
                let (next_key, suffix) = coord.split_at(prefix);
                if next_key != key {
                    lookahead = Some((coord, value));
                    break;
                }

                block[offset(suffix, &shape)?] = value;
            }

            let block = DenseBlock::new(dtype, shape.clone(), block);
            Ok(Some((
                TensorItem::Sparse(key.to_vec(), Some(block)),
                (entries, shape, lookahead),
            )))
        },
    )
    .boxed()
}

fn allocate(shape: &[u64], limit: usize) -> TCResult<(Vec<Number>, usize)> {
    let over_budget = || {
        TCError::payload_too_large(
            "Tensor item exceeds the projection byte bound",
            Pressure::new("/collection/tensor/item", PressureReason::QuotaExceeded),
        )
    };

    let count = usize::try_from(tensor_size(shape)?).map_err(|_| over_budget())?;
    let bytes = count
        .checked_mul(size_of::<Number>())
        .and_then(|bytes| bytes.checked_add(metadata_bytes(shape.len())))
        .ok_or_else(over_budget)?;

    if bytes > limit {
        return Err(over_budget());
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(TCError::bad_request)?;

    Ok((values, count))
}

fn offset(coord: &[u64], shape: &[u64]) -> TCResult<usize> {
    if coord.len() != shape.len() || coord.iter().zip(shape).any(|(i, dim)| i >= dim) {
        return Err(TCError::bad_request("invalid sparse block coordinate"));
    }

    let flat = coord
        .iter()
        .zip(shape)
        .fold(0, |flat, (i, dim)| flat * dim + i);

    usize::try_from(flat).map_err(TCError::bad_request)
}

#[cfg(test)]
#[path = "../../../tests/unit/tensor/items.rs"]
mod tests;

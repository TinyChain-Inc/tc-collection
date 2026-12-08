use fensor::{
    Layout, Shape, TensorElement, TensorExpression, TensorFileEntry, TensorGeometry, TensorRead,
    TensorTransform,
};
use tc_error::{TCError, TCResult};
use tc_ir::TxnId;

use super::storage::{Snapshot, TensorBase};
use crate::StorageContext;

type Reservation<'a, Txn, T> = (&'a TensorBase<Txn, T>, std::ops::Range<u64>);

/// A typed Tensor payload with private storage, geometry, and expression ownership.
/// Only a base can mutate storage; transformations always produce read-only values.
#[derive(Clone)]
pub struct TensorAccess<Txn: StorageContext, T: TensorElement>
where
    Txn::File: TensorFileEntry<T>,
{
    source: Source<Txn, T>,
}

#[derive(Clone)]
enum Source<Txn: StorageContext, T: TensorElement>
where
    Txn::File: TensorFileEntry<T>,
{
    Base(Box<TensorBase<Txn, T>>),
    Geometry(Box<fensor::TensorView<TensorBase<Txn, T>>>),
    Expression(Box<TensorExpression<T>>, TxnId),
}

macro_rules! transform {
    ($method:ident, $arg:ident, $ty:ty) => {
        pub(super) fn $method(self, $arg: $ty) -> TCResult<Self> {
            let result = match self.source {
                Source::Base(owner) => {
                    Self::from_view(fensor::TensorView::new(*owner).$method($arg)?)
                }
                Source::Geometry(view) => Self::from_view(view.$method($arg)?),
                Source::Expression(expr, id) => Self::computed((*expr).$method($arg)?, id),
            };

            super::TensorSchema::validate_geometry(result.shape(), result.layout())?;
            Ok(result)
        }
    };
}

impl<Txn: StorageContext, T: TensorElement> TensorAccess<Txn, T>
where
    Txn::File: TensorFileEntry<T>,
{
    pub(super) fn dtype(&self) -> fensor::NumberType {
        T::dtype()
    }

    pub(super) fn shape(&self) -> &[u64] {
        match &self.source {
            Source::Base(owner) => owner.shape(),
            Source::Geometry(view) => view.shape(),
            Source::Expression(expr, _) => expr.shape(),
        }
    }

    pub(super) fn layout(&self) -> Layout {
        match &self.source {
            Source::Base(owner) => owner.layout(),
            Source::Geometry(view) => view.layout(),
            Source::Expression(expr, _) => expr.layout(),
        }
    }

    pub(super) fn size(&self) -> fensor::Result<u64> {
        match &self.source {
            Source::Base(owner) => owner.size(),
            Source::Geometry(view) => view.size(),
            Source::Expression(expr, _) => expr.size(),
        }
    }

    pub(super) fn computed(expression: TensorExpression<T>, id: TxnId) -> Self {
        Self {
            source: Source::Expression(Box::new(expression), id),
        }
    }

    pub(super) fn from_base(base: TensorBase<Txn, T>) -> Self {
        Self {
            source: Source::Base(Box::new(base)),
        }
    }

    fn from_view(view: fensor::TensorView<TensorBase<Txn, T>>) -> Self {
        Self {
            source: Source::Geometry(Box::new(view)),
        }
    }

    pub(super) fn into_read_only(self) -> Self {
        match self.source {
            Source::Base(owner) => Self::from_view(fensor::TensorView::new(*owner)),
            _ => self,
        }
    }

    pub(super) fn base(&self) -> TCResult<&TensorBase<Txn, T>> {
        self.as_base()
            .ok_or_else(|| TCError::unsupported("Tensor views are read-only"))
    }

    pub(super) fn as_base(&self) -> Option<&TensorBase<Txn, T>> {
        match &self.source {
            Source::Base(owner) => Some(owner),
            _ => None,
        }
    }

    pub(super) fn is_persistent(&self) -> bool {
        self.as_base().is_some()
    }

    pub(super) async fn expression(&self, id: TxnId) -> TCResult<TensorExpression<T>> {
        let snapshot = if let Some((owner, range)) = self.reservation()? {
            Some(owner.read_snapshot(id, range).await?)
        } else {
            None
        };

        self.expression_from_snapshot(id, snapshot)
    }

    pub(super) fn try_expression(&self, id: TxnId) -> TCResult<TensorExpression<T>> {
        let snapshot = self
            .reservation()?
            .map(|(owner, range)| owner.try_read_snapshot(id, range))
            .transpose()?;
        self.expression_from_snapshot(id, snapshot)
    }

    /// Coalesce the bounded operand list before acquiring any owner reservation.
    pub(super) fn expressions<const N: usize>(
        inputs: [&Self; N],
        id: TxnId,
    ) -> TCResult<[TensorExpression<T>; N]> {
        let mut requests: Vec<Reservation<'_, Txn, T>> = Vec::with_capacity(N);
        let mut selections = [None; N];
        for (input, selection) in inputs.iter().zip(&mut selections) {
            let Some((owner, range)) = input.reservation()? else {
                continue;
            };

            let index = if let Some((index, (_, existing))) = requests
                .iter_mut()
                .enumerate()
                .find(|(_, (previous, _))| previous.same(owner))
            {
                existing.start = existing.start.min(range.start);
                existing.end = existing.end.max(range.end);
                index
            } else {
                let index = requests.len();
                requests.push((owner, range));
                index
            };

            *selection = Some(index);
        }

        // Failure drops every acquired snapshot. Never wait while holding another owner:
        // reciprocal expressions could otherwise deadlock across collection owners.
        let snapshots = requests
            .into_iter()
            .map(|(owner, range)| owner.try_read_snapshot(id, range))
            .collect::<TCResult<Vec<_>>>()?;

        inputs
            .into_iter()
            .zip(selections)
            .map(|(input, selection)| {
                input.expression_from_snapshot(id, selection.map(|index| snapshots[index].clone()))
            })
            .collect::<TCResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| unreachable!("operand count changed"))
    }

    pub(super) fn reservation(&self) -> TCResult<Option<Reservation<'_, Txn, T>>> {
        match &self.source {
            Source::Base(base) => Ok(Some((base, 0..base.geometry().block_count()))),
            Source::Geometry(view) => Ok(Some((
                view.source(),
                view.logical_block_range(view.source().geometry())?,
            ))),
            Source::Expression(..) => Ok(None),
        }
    }

    pub(super) fn expression_from_snapshot(
        &self,
        id: TxnId,
        snapshot: Option<Snapshot<Txn::File, T>>,
    ) -> TCResult<TensorExpression<T>> {
        match (&self.source, snapshot) {
            (Source::Base(_), Some(snapshot)) => {
                Ok(TensorExpression::new(fensor::TensorView::new(snapshot))?)
            }
            (Source::Geometry(view), Some(snapshot)) => {
                Ok(TensorExpression::new(view.with_source(snapshot)?)?)
            }
            (Source::Expression(expr, bound), None) => {
                Ok(Self::bound_expression(expr, *bound, id)?.clone())
            }
            _ => unreachable!("snapshot selection must match the Tensor source"),
        }
    }

    fn bound_expression(
        expression: &TensorExpression<T>,
        bound: TxnId,
        id: TxnId,
    ) -> TCResult<&TensorExpression<T>> {
        if id != bound {
            return Err(TCError::bad_request(
                "computed Tensor belongs to a different transaction",
            ));
        }

        Ok(expression)
    }

    pub(super) async fn read_value(&self, id: TxnId, coord: &[u64]) -> TCResult<T> {
        match &self.source {
            Source::Base(owner) => owner.read_value(id, coord).await,
            Source::Geometry(view) => {
                view.source()
                    .read_value(id, &view.resolve_base_coord(coord)?)
                    .await
            }
            Source::Expression(expr, bound) => Ok(Self::bound_expression(expr, *bound, id)?
                .read_value(coord)
                .await?),
        }
    }

    transform!(reshape, shape, Shape);
    transform!(broadcast, shape, Shape);
    transform!(slice, range, fensor::Range);
    transform!(transpose, permutation, Option<fensor::Axes>);
    transform!(flip, axis, usize);
    transform!(squeeze, axes, fensor::Axes);
    transform!(unsqueeze, axes, fensor::Axes);
}

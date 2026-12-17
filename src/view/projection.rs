//! Typed native streams from transaction-consistent collection views.

use futures::stream::BoxStream;
use tc_error::{TCError, TCResult};
use tc_value::Value;

use super::CollectionView;
use crate::{TensorItem, TensorItems};

/// A pull-driven stream of logical collection items.
pub type CollectionStream<T> = BoxStream<'static, TCResult<T>>;

/// Consume a view to produce a logical stream and its opening metadata.
///
/// Implementations belong to this crate so a scoped caller can attach its read
/// permit to the returned stream and account for the full lifetime of the view.
/// Callers check the scope around each item read. `check` also lets a
/// projection check it while consuming multiple inputs to produce one item.
pub trait CollectionProjection: private::Sealed + Send {
    type Item: Send + 'static;
    type Metadata;

    fn project(
        self,
        view: CollectionView,
        check: impl Fn() -> TCResult<()> + Send + 'static,
    ) -> TCResult<(Self::Metadata, CollectionStream<Self::Item>)>;
}

/// BTree keys or Table rows, with the primary-key width for Tables.
pub struct Rows;

impl private::Sealed for Rows {}

impl CollectionProjection for Rows {
    type Item = Value;
    type Metadata = Option<usize>;

    fn project(
        self,
        view: CollectionView,
        _check: impl Fn() -> TCResult<()> + Send + 'static,
    ) -> TCResult<(Self::Metadata, CollectionStream<Self::Item>)> {
        match view {
            CollectionView::BTree(view) => Ok((None, view.rows)),
            CollectionView::Table(view) => Ok((Some(view.schema.key().len()), view.rows)),
            CollectionView::Tensor(_) => {
                Err(TCError::bad_request("expected a BTree or Table result"))
            }
        }
    }
}

/// Tensor numbers or full-coordinate entries.
pub struct Elements;

impl private::Sealed for Elements {}

impl CollectionProjection for Elements {
    type Item = TensorItem;
    type Metadata = ();

    fn project(
        self,
        view: CollectionView,
        check: impl Fn() -> TCResult<()> + Send + 'static,
    ) -> TCResult<(Self::Metadata, CollectionStream<Self::Item>)> {
        Ok(((), tensor_items(view, check)?.into_elements()))
    }
}

/// Dense slices, sparse keys, or sparse key–block pairs.
pub struct Items {
    keys_only: Option<bool>,
    limit: usize,
}

impl Items {
    /// Select layout-based iteration with `None`, sparse keys with `Some(true)`,
    /// or sparse key–block pairs with `Some(false)`. The limit bounds the bytes
    /// of each materialized slice or block.
    pub fn new(keys_only: Option<bool>, limit: usize) -> Self {
        Self { keys_only, limit }
    }
}

impl private::Sealed for Items {}

impl CollectionProjection for Items {
    type Item = TensorItem;
    type Metadata = ();

    fn project(
        self,
        view: CollectionView,
        check: impl Fn() -> TCResult<()> + Send + 'static,
    ) -> TCResult<(Self::Metadata, CollectionStream<Self::Item>)> {
        let items = tensor_items(view, check)?
            .into_items(self.keys_only, self.limit)
            .map_err(|failure| failure.0)?;
        Ok(((), items))
    }
}

fn tensor_items(
    view: CollectionView,
    check: impl Fn() -> TCResult<()> + Send + 'static,
) -> TCResult<TensorItems> {
    match view {
        CollectionView::Tensor(view) => Ok(view.into_elements(check)),
        _ => Err(TCError::bad_request("expected a Tensor result")),
    }
}

mod private {
    pub trait Sealed {}
}

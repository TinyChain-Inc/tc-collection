#![forbid(unsafe_code)]
#![deny(clippy::needless_question_mark)]

mod class;
mod decode;
mod persistence;
mod persistent_file;
mod stream;
mod view;

pub mod btree;
pub mod collection;
pub mod route;
pub mod table;
pub mod tensor;

pub use fensor::TensorMetadata;
#[cfg(feature = "complex")]
pub use fensor::complex::{Complex32 as TensorComplex32, Complex64 as TensorComplex64};
use freqfs::DirLock;
use tc_error::{TCError, TCResult};
use tc_ir::Transaction;

pub use btree::BTreeColumnSchema;
pub use class::{BTreeType, CollectionType, TableType, TensorType};
pub use collection::Collection;
pub use decode::{RowReader, decode_collection, encode_payload};
pub use persistence::storage::CollectionMetadata;
pub use persistent_file::{CollectionFile, CollectionNode, PersistentFile};
pub use route::CollectionState;
pub use table::Table;
pub use tensor::{TensorHeader, TensorItem, TensorItems, TensorLiteral, TensorReader, TensorRowDecoder};
pub use view::{CollectionView, projection};

/// Host-local allocation for fresh literals and independent transaction-local values.
///
/// The protocol identity is inherited unchanged by child contexts. Only the
/// caller-provided implementation knows how to resolve the current directory.
pub trait StorageContext: Transaction + Clone + Send + Sync + 'static {
    type File: CollectionFile;

    /// Apply caller recovery policy before storage errors lose their native provenance.
    /// Standalone callers retain the error and own recovery; host contexts may terminate.
    fn storage_error(&self, error: TCError) -> TCError {
        error
    }

    fn context(&self) -> impl std::future::Future<Output = TCResult<DirLock<Self::File>>> + Send;

    fn subcontext(&self, name: impl Into<String>) -> Self;

    fn subcontext_unique(&self) -> Self;
}

/// Construct an independent transactional value from a transaction-visible source.
///
/// The destination must be empty, unpublished storage exclusively delegated by
/// the caller. Copying preserves source visibility and observable ordering and
/// synchronizes the constructed value; it does not decide the source transaction.
/// Failed or cancelled copying may leave partial destination contents, whose
/// cleanup belongs to the caller. Sources may be borrowed for scoped copying.
pub trait CopyFrom<Source>: Sized {
    type Txn: StorageContext;

    fn copy_from(
        txn: &Self::Txn,
        dir: DirLock<<Self::Txn as StorageContext>::File>,
        source: Source,
    ) -> impl std::future::Future<Output = TCResult<Self>> + Send;
}

/// Stage a replacement in an existing mutable collection's transaction.
///
/// Source and destination must be compatible owners, not read-only views.
/// The source is read at the supplied transaction; successful staging replaces
/// pending destination state without deciding or synchronizing the transaction.
/// Self-restoration is a no-op only for a writable transaction. Conflicting
/// reservations reject without waiting. Failed or cancelled staging preserves
/// the previous pending state. Lifecycle cleanup or strict reopening reclaims
/// unreachable staging allocations beneath the destination owner.
pub trait Restore {
    type Txn: StorageContext;

    fn restore(
        &self,
        txn: &Self::Txn,
        source: &Self,
    ) -> impl std::future::Future<Output = TCResult<()>> + Send;
}

/// Native BTree access for file delegation. Persist nodes through `fensor::SparseNode`.
pub type TensorSparseNode<T> = b_tree::Node<Vec<Vec<fensor::SparseCell<T>>>>;

pub type TensorIndexNode = b_table::Node<u64>;

#[cfg(test)]
#[path = "../tests/common/unit.rs"]
mod test;

#[cfg(all(test, feature = "benchmarks"))]
#[path = "../tests/benchmark/persistence.rs"]
mod persistence_benchmark;
#[cfg(all(test, feature = "benchmarks"))]
#[path = "../tests/benchmark/tensor.rs"]
mod tensor_benchmark;

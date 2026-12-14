//! Typed blocks for the shared logical Tensor payload.

use destream::en;
use futures::{Stream, StreamExt, TryStreamExt, stream, stream::BoxStream};
use num_complex::{Complex32, Complex64};
use number_general::{Complex, ComplexType, FloatType, IntType, Number, UIntType};
use safecast::CastFrom;
use tc_error::{TCError, TCResult};
use tc_value::NumberType;

use super::super::elements_from_blocks;
use super::{Schema, TensorLiteral};

type Blocks<T> = BoxStream<'static, TCResult<Vec<T>>>;
type Entry = (Vec<u64>, Number);

pub(super) enum Contents<S> {
    Dense(DenseBlocks),
    Sparse(S),
}

impl<'en, S> en::IntoStream<'en> for Contents<S>
where
    S: Stream<Item = TCResult<Entry>> + Send + 'en,
{
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        match self {
            Self::Dense(blocks) => blocks.into_stream(encoder),
            Self::Sparse(entries) => encoder
                .try_encode_seq_stream(entries.map_ok(SparseEntry).map_err(en::Error::custom)),
        }
    }
}

struct Coordinate(Vec<u64>);

impl<'en> en::IntoStream<'en> for Coordinate {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        encoder.encode_array_u64(stream::iter([self.0]))
    }
}

impl<'en> en::IntoStream<'en> for Schema {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let axis = self.wire_axis();
        let dtype = Self::dtype_value(self.dtype);
        let shape = Coordinate(self.shape);
        match axis {
            Some(axis) => (dtype, shape, axis as u64).into_stream(encoder),
            None => (dtype, shape).into_stream(encoder),
        }
    }
}

macro_rules! dense_blocks {
    ($($variant:ident: $ty:ty, $dtype:pat, $cast:expr, $encode:ident $(=> $pair:expr)?;)*) => {
        pub(super) enum DenseBlocks {
            $($variant(Blocks<$ty>),)*
        }

        impl DenseBlocks {
            pub(super) fn literal(tensor: TensorLiteral) -> TCResult<Self> {
                match tensor.dtype() {
                    $($dtype => Ok(Self::$variant(literal_blocks(tensor, $cast))),)*
                    _ => Err(TCError::bad_request("unsupported dense Tensor dtype")),
                }
            }

            pub(super) fn into_elements(self) -> BoxStream<'static, TCResult<Number>> {
                match self {
                    $(Self::$variant(blocks) => elements_from_blocks(blocks),)*
                }
            }
        }

        impl<'en> en::IntoStream<'en> for DenseBlocks {
            fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
                match self {
                    $(Self::$variant(blocks) => {
                        let blocks = blocks.map_err(en::Error::custom);
                        $(let blocks = blocks.map_ok(|block| block.into_iter().map($pair));)?
                        encoder.$encode(blocks)
                    },)*
                }
            }
        }

        $(
            impl From<Blocks<$ty>> for DenseBlocks {
                fn from(blocks: Blocks<$ty>) -> Self {
                    Self::$variant(blocks)
                }
            }
        )*
    }
}

dense_blocks! {
    U8: u8, NumberType::UInt(UIntType::U8), u8::cast_from, try_encode_array_u8;
    U16: u16, NumberType::UInt(UIntType::U16), u16::cast_from, try_encode_array_u16;
    U32: u32, NumberType::UInt(UIntType::U32), u32::cast_from, try_encode_array_u32;
    U64: u64, NumberType::UInt(UIntType::U64), u64::cast_from, try_encode_array_u64;
    I8: i8, NumberType::Int(IntType::I8), i8::cast_from, try_encode_array_i8;
    I16: i16, NumberType::Int(IntType::I16), i16::cast_from, try_encode_array_i16;
    I32: i32, NumberType::Int(IntType::I32), i32::cast_from, try_encode_array_i32;
    I64: i64, NumberType::Int(IntType::I64), i64::cast_from, try_encode_array_i64;
    F32: f32, NumberType::Float(FloatType::F32), f32::cast_from, try_encode_array_f32;
    F64: f64, NumberType::Float(FloatType::F64), f64::cast_from, try_encode_array_f64;
    C32: Complex32, NumberType::Complex(ComplexType::C32), complex32,
        try_encode_array_f32_pairs => |value: Complex32| [value.re, value.im];
    C64: Complex64, NumberType::Complex(ComplexType::C64), complex64,
        try_encode_array_f64_pairs => |value: Complex64| [value.re, value.im];
}

fn complex32(value: Number) -> Complex32 {
    let Number::Complex(Complex::C32(value)) = value else {
        unreachable!("validated complex Tensor value");
    };

    value
}

fn complex64(value: Number) -> Complex64 {
    let Number::Complex(Complex::C64(value)) = value else {
        unreachable!("validated complex Tensor value");
    };

    value
}

fn literal_blocks<T: Send + 'static>(
    tensor: TensorLiteral,
    cast: impl Fn(Number) -> T + Send + 'static,
) -> Blocks<T> {
    const BLOCK_LEN: usize = 1024;
    stream::iter((0..tensor.len()).step_by(BLOCK_LEN))
        .map(move |start| {
            let end = start.saturating_add(BLOCK_LEN).min(tensor.len());
            Ok((start..end)
                .map(|i| cast(tensor.row(i).expect("validated dense Tensor index").1))
                .collect())
        })
        .boxed()
}

struct SparseEntry(Entry);
struct EntryValue(Number);

impl<'en> en::IntoStream<'en> for SparseEntry {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let (coord, value) = self.0;
        (Coordinate(coord), EntryValue(value)).into_stream(encoder)
    }
}

impl<'en> en::IntoStream<'en> for EntryValue {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        match self.0 {
            Number::Complex(Complex::C32(value)) => {
                encoder.encode_array_f32(stream::iter([[value.re, value.im]]))
            }
            Number::Complex(Complex::C64(value)) => {
                encoder.encode_array_f64(stream::iter([[value.re, value.im]]))
            }
            value => value.into_stream(encoder),
        }
    }
}

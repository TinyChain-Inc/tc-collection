use destream::de::{self, FromStream};
use futures::{StreamExt, TryStreamExt, stream};
use number_general::{Number, NumberClass};
use safecast::CastFrom;
use tc_error::{TCError, TCResult};
use tc_value::{NumberType, Value, ValueType};

use super::{
    Shape, Tensor, TensorAccess, TensorBase, TensorSchema, checked_value,
    schema::{
        MAX_TENSOR_METADATA_RANK, complex_value, dimension, sparse_axis, tensor_size,
        validate_dtype,
    },
};
use crate::{
    StorageContext,
    decode::{Rows, require_field},
};

mod dense;
mod items;
mod view;
mod wire;

pub use dense::DenseBlock;
pub use items::{TensorItem, TensorItems};
pub use view::TensorView;

use wire::{Contents, DenseBlocks};

/// The declared Tensor schema and contents framing, before layout inference.
pub struct TensorHeader {
    schema: Schema,
    contents: Framing,
    size: u64,
}

enum Framing {
    Rows(Rows),
    Packed(de::Container),
}

impl TensorHeader {
    /// Read the header without consuming any part of the first row.
    pub async fn open<D: de::Decoder>(decoder: &mut D) -> Result<Self, D::Error> {
        let (schema, payload) = Rows::open_payload::<Schema, _>(decoder).await?;
        let size = tensor_size(&schema.shape).map_err(de::Error::custom)?;
        let contents = if decoder.open_array().await? {
            if schema.axis.is_some() {
                return Err(de::Error::custom("packed dense Tensor has a sparse axis"));
            }

            Framing::Packed(payload)
        } else {
            Framing::Rows(Rows::open_rows(payload, decoder).await?)
        };

        Ok(Self {
            schema,
            contents,
            size,
        })
    }

    /// Resolve the layout, retaining any first-row delimiter opened by the probe.
    pub async fn resolve<D: de::Decoder>(self, decoder: &mut D) -> Result<TensorReader, D::Error> {
        let Self {
            schema,
            contents,
            size,
        } = self;

        let contents = match contents {
            Framing::Packed(payload) => ReadContents::Dense(DenseReader {
                source: DenseSource::Packed {
                    payload,
                    done: false,
                },
                remaining: size,
            }),
            Framing::Rows(rows) => {
                let mut first_pair = None;
                let axis = if let Some(axis) = schema.axis {
                    Some(axis)
                } else if schema.shape.is_empty() {
                    None
                } else {
                    // A sparse entry starts with a coordinate. A complex value
                    // starts with a real component. Empty contents are sparse.
                    let sparse = if rows.at_end() {
                        true
                    } else if decoder.peek_kind().await? == de::Kind::Seq {
                        let pair = decoder.open_container(de::Kind::Seq, Some(2)).await?;
                        let sparse = pair.slot() != de::Slot::End
                            && (decoder.peek_kind().await? == de::Kind::Seq
                                || decoder.peek_array().await?);

                        first_pair = Some(pair);
                        sparse
                    } else {
                        false
                    };

                    if sparse {
                        Some(sparse_axis(&schema.shape, None).map_err(de::Error::custom)?)
                    } else {
                        None
                    }
                };

                match axis {
                    Some(axis) => ReadContents::Sparse(SparseReader {
                        rows,
                        first_pair,
                        axis,
                        previous: None,
                    }),
                    None => ReadContents::Dense(DenseReader {
                        source: DenseSource::Rows { rows, first_pair },
                        remaining: size,
                    }),
                }
            }
        };

        Ok(TensorReader { schema, contents })
    }
}

/// Read logical Tensor values without allocating native storage or collecting rows.
pub struct TensorReader {
    schema: Schema,
    contents: ReadContents,
}

enum ReadContents {
    Dense(DenseReader),
    Sparse(SparseReader),
}

/// A decoder owned by a streaming response, with admission for each physical row.
pub trait TensorRowDecoder: Send + 'static {
    type Decoder: de::Decoder;

    fn begin_row(&mut self) -> TCResult<&mut Self::Decoder>;

    fn end_row<T>(
        &mut self,
        result: Result<T, <Self::Decoder as de::Decoder>::Error>,
    ) -> TCResult<T>;

    /// Complete the enclosing response within the allowance opened for the payload close.
    fn finish(
        self,
        payload: Result<(), <Self::Decoder as de::Decoder>::Error>,
    ) -> impl std::future::Future<Output = TCResult<()>> + Send;
}

impl TensorReader {
    pub fn dtype(&self) -> NumberType {
        self.schema.dtype
    }

    pub fn shape(&self) -> &[u64] {
        &self.schema.shape
    }

    pub fn sparse_axis(&self) -> Option<usize> {
        match &self.contents {
            ReadContents::Dense(_) => None,
            ReadContents::Sparse(reader) => Some(reader.axis),
        }
    }

    /// Bind the resolved layout to the decoder that supplies its elements.
    pub fn into_elements<S: TensorRowDecoder>(self, decoder: S) -> TensorItems {
        let Self { schema, contents } = self;
        let dtype = schema.dtype;

        macro_rules! rows {
            ($reader:ident, $metadata:ident, $arg:expr) => {
                stream::try_unfold(
                    ($reader, $metadata, decoder),
                    move |(mut reader, $metadata, mut source)| async move {
                        let result = reader.next($arg, source.begin_row()?).await;
                        match source.end_row(result)? {
                            Some(value) => Ok(Some((value, (reader, $metadata, source)))),
                            None => {
                                let payload = reader.finish(source.begin_row()?).await;
                                source.finish(payload).await?;
                                Ok(None)
                            }
                        }
                    },
                )
                .boxed()
            };
        }

        match contents {
            ReadContents::Dense(reader) => {
                TensorItems::dense(dtype, schema.shape, rows!(reader, dtype, dtype))
            }
            ReadContents::Sparse(reader) => {
                let axis = reader.axis;
                TensorItems::sparse(
                    dtype,
                    schema.shape.clone(),
                    axis,
                    rows!(reader, schema, &schema),
                )
            }
        }
    }
}

struct DenseReader {
    source: DenseSource,
    remaining: u64,
}

enum DenseSource {
    Rows {
        rows: Rows,
        first_pair: Option<de::Container>,
    },
    Packed {
        payload: de::Container,
        done: bool,
    },
}

impl DenseReader {
    async fn next<D: de::Decoder>(
        &mut self,
        dtype: NumberType,
        decoder: &mut D,
    ) -> Result<Option<Number>, D::Error> {
        let value = match &mut self.source {
            DenseSource::Packed { done: true, .. } => None,
            DenseSource::Packed { done, .. } => {
                let value = decoder.next_array_element(NumericLeaf).await?;
                *done = value.is_none();
                match value {
                    Some(re) if matches!(dtype, NumberType::Complex(_)) => {
                        Some(read_packed_complex(re, decoder).await?)
                    }
                    value => value,
                }
            }
            DenseSource::Rows { rows, .. } if rows.at_end() => None,
            DenseSource::Rows { rows, first_pair } => {
                let value = match first_pair.take() {
                    Some(pair) => decode_complex(pair, decoder).await?,
                    None => decode_number(decoder).await?,
                };

                rows.finish_row(decoder).await?;
                Some(value)
            }
        };

        let Some(value) = value else {
            return if self.remaining == 0 {
                Ok(None)
            } else {
                Err(de::Error::custom("incomplete dense Tensor contents"))
            };
        };

        take_dense(&mut self.remaining).map_err(de::Error::custom)?;
        cast_dense(dtype, value)
            .map(Some)
            .map_err(de::Error::custom)
    }

    async fn finish<D: de::Decoder>(self, decoder: &mut D) -> Result<(), D::Error> {
        if self.remaining != 0 {
            return Err(de::Error::custom("unconsumed Tensor contents"));
        }

        match self.source {
            DenseSource::Rows { rows, .. } => finish_rows(rows, decoder).await,
            DenseSource::Packed {
                payload,
                done: true,
            } => Rows::finish_payload(payload, decoder).await,
            DenseSource::Packed { .. } => Err(de::Error::custom("unconsumed Tensor contents")),
        }
    }
}

struct SparseReader {
    rows: Rows,
    first_pair: Option<de::Container>,
    axis: usize,
    previous: Option<Vec<u64>>,
}

impl SparseReader {
    async fn next<D: de::Decoder>(
        &mut self,
        schema: &Schema,
        decoder: &mut D,
    ) -> Result<Option<(Vec<u64>, Number)>, D::Error> {
        if self.rows.at_end() {
            return Ok(None);
        }

        let pair = match self.first_pair.take() {
            Some(pair) => pair,
            None => decoder.open_container(de::Kind::Seq, Some(2)).await?,
        };

        let (coord, value) = decode_entry(schema.shape.len(), pair, decoder).await?;
        let value = sparse_value(
            schema.dtype,
            &schema.shape,
            self.previous.as_deref(),
            &coord,
            value,
        )
        .map_err(de::Error::custom)?;

        self.previous
            .get_or_insert_with(Vec::new)
            .clone_from(&coord);
        self.rows.finish_row(decoder).await?;
        Ok(Some((coord, value)))
    }

    async fn finish<D: de::Decoder>(self, decoder: &mut D) -> Result<(), D::Error> {
        finish_rows(self.rows, decoder).await
    }
}

async fn finish_rows<D: de::Decoder>(rows: Rows, decoder: &mut D) -> Result<(), D::Error> {
    if rows.at_end() {
        rows.finish(decoder).await
    } else {
        Err(de::Error::custom("unconsumed Tensor contents"))
    }
}

struct Schema {
    dtype: NumberType,
    shape: Vec<u64>,
    axis: Option<usize>,
}

impl Schema {
    fn new(dtype: NumberType, shape: Vec<u64>, axis: Option<usize>) -> Self {
        Self { dtype, shape, axis }
    }

    fn wire_axis(&self) -> Option<usize> {
        self.axis.filter(|axis| axis + 1 < self.shape.len())
    }

    fn dtype_value(dtype: NumberType) -> Value {
        Value::cast_from(ValueType::Number(dtype))
    }

    fn value(dtype: NumberType, shape: &[u64], axis: Option<usize>) -> Value {
        let mut fields = vec![
            Self::dtype_value(dtype),
            Value::Tuple(shape.iter().copied().map(Value::from).collect()),
        ];

        fields.extend(axis.map(|axis| Value::from(axis as u64)));
        Value::Tuple(fields)
    }
}

/// The native storage descriptor retains the selected axis for strict reopening.
impl From<TensorSchema> for Value {
    fn from(schema: TensorSchema) -> Self {
        Schema::value(schema.dtype(), schema.shape(), schema.sparse_axis())
    }
}

impl FromStream for TensorSchema {
    type Context = ();

    async fn from_stream<D: de::Decoder>(_: (), decoder: &mut D) -> Result<Self, D::Error> {
        let Schema { dtype, shape, axis } = Schema::from_stream((), decoder).await?;
        Self::new(dtype, shape.into(), axis).map_err(de::Error::custom)
    }
}

impl FromStream for Schema {
    type Context = ();

    async fn from_stream<D: de::Decoder>(_: (), decoder: &mut D) -> Result<Self, D::Error> {
        let mut sequence = decoder.open_container(de::Kind::Seq, None).await?;
        require_field::<D::Error>(&sequence)?;
        let dtype = String::from_stream((), decoder).await?;
        decoder.finish_child(&mut sequence).await?;
        let dtype = super::schema::dtype(Value::from(dtype)).map_err(de::Error::custom)?;
        validate_dtype(dtype).map_err(de::Error::custom)?;

        require_field::<D::Error>(&sequence)?;
        let shape = decode_dimensions(MAX_TENSOR_METADATA_RANK, decoder).await?;
        decoder.finish_child(&mut sequence).await?;
        let axis = if sequence.slot() == de::Slot::End {
            None
        } else {
            let axis = usize::try_from(
                dimension(decode_number(decoder).await?).map_err(de::Error::custom)?,
            )
            .map_err(de::Error::custom)?;

            let axis = sparse_axis(&shape, Some(axis)).map_err(de::Error::custom)?;
            decoder.finish_child(&mut sequence).await?;
            Some(axis)
        };

        if sequence.slot() != de::Slot::End {
            return Err(de::Error::custom("unexpected Tensor schema field"));
        }

        Ok(Self::new(dtype, shape, axis))
    }
}

/// Validate one ordered sparse element and normalize it to the tensor dtype.
fn sparse_value(
    dtype: NumberType,
    shape: &[u64],
    previous: Option<&[u64]>,
    coord: &[u64],
    value: Number,
) -> TCResult<Number> {
    if coord.len() != shape.len() {
        return Err(TCError::bad_request("sparse coordinate rank mismatch"));
    }

    if coord.iter().zip(shape).any(|(index, dim)| index >= dim) {
        return Err(TCError::bad_request(
            "sparse Tensor coordinate is outside its shape",
        ));
    }

    if previous.is_some_and(|previous| previous >= coord) {
        return Err(TCError::bad_request(
            "sparse Tensor coordinates must be ordered and unique",
        ));
    }

    let value = dtype.try_cast(value).map_err(TCError::bad_request)?;
    if value == Number::from(0u64) {
        return Err(TCError::bad_request(
            "sparse Tensor entries must be nonzero",
        ));
    }

    Ok(value)
}

fn take_dense(remaining: &mut u64) -> TCResult<()> {
    *remaining = remaining
        .checked_sub(1)
        .ok_or_else(|| TCError::bad_request("too many dense Tensor values"))?;

    Ok(())
}

fn cast_dense(dtype: NumberType, value: Number) -> TCResult<Number> {
    dtype.try_cast(value).map_err(TCError::bad_request)
}

async fn decode_dimensions<D: de::Decoder>(
    limit: usize,
    decoder: &mut D,
) -> Result<Vec<u64>, D::Error> {
    let mut dims = Vec::new();
    let mut sequence = if decoder.open_array().await? {
        None
    } else {
        Some(decoder.open_container(de::Kind::Seq, None).await?)
    };

    loop {
        let value = match &mut sequence {
            Some(sequence) if sequence.slot() == de::Slot::End => break,
            Some(sequence) => {
                let value = decoder.decode_any(NumericLeaf).await?;
                decoder.finish_child(sequence).await?;
                value
            }
            None => match decoder.next_array_element(NumericLeaf).await? {
                Some(value) => value,
                None => break,
            },
        };

        if dims.len() == limit {
            return Err(de::Error::custom("too many Tensor dimensions"));
        }

        dims.push(dimension(value).map_err(de::Error::custom)?);
    }

    Ok(dims)
}

async fn decode_entry<D: de::Decoder>(
    rank: usize,
    mut sequence: de::Container,
    decoder: &mut D,
) -> Result<(Vec<u64>, Number), D::Error> {
    require_field::<D::Error>(&sequence)?;
    let coord = decode_dimensions(rank, decoder).await?;
    decoder.finish_child(&mut sequence).await?;
    require_field::<D::Error>(&sequence)?;
    let value = decode_number(decoder).await?;
    decoder.finish_child(&mut sequence).await?;
    require_pair_end::<D::Error>(&sequence)?;

    Ok((coord, value))
}

async fn decode_number<D: de::Decoder>(decoder: &mut D) -> Result<Number, D::Error> {
    if decoder.open_array().await? {
        let re = decoder
            .next_array_element(NumericLeaf)
            .await?
            .ok_or_else(|| de::Error::custom("missing packed complex Tensor component"))?;

        let value = read_packed_complex(re, decoder).await?;
        if decoder.next_array_element(NumericLeaf).await?.is_some() {
            return Err(de::Error::custom(
                "too many packed complex Tensor components",
            ));
        }

        return Ok(value);
    }

    match decoder.peek_kind().await? {
        de::Kind::Seq => {
            let pair = decoder.open_container(de::Kind::Seq, Some(2)).await?;
            decode_complex(pair, decoder).await
        }
        de::Kind::Leaf => decoder.decode_any(NumericLeaf).await,
        de::Kind::Map => Err(de::Error::custom("expected numeric Tensor value")),
    }
}

async fn read_packed_complex<D: de::Decoder>(
    re: Number,
    decoder: &mut D,
) -> Result<Number, D::Error> {
    let im = decoder
        .next_array_element(NumericLeaf)
        .await?
        .ok_or_else(|| de::Error::custom("missing packed complex Tensor component"))?;

    complex_value(re, im).map_err(de::Error::custom)
}

async fn decode_complex<D: de::Decoder>(
    mut pair: de::Container,
    decoder: &mut D,
) -> Result<Number, D::Error> {
    require_field::<D::Error>(&pair)?;
    let re = decoder.decode_any(NumericLeaf).await?;
    decoder.finish_child(&mut pair).await?;
    require_field::<D::Error>(&pair)?;
    let im = decoder.decode_any(NumericLeaf).await?;
    decoder.finish_child(&mut pair).await?;
    require_pair_end::<D::Error>(&pair)?;

    complex_value(re, im).map_err(de::Error::custom)
}

// The decoder widens smaller real primitives losslessly through the visitor
// defaults. Keep typed conversion separate from recognition of a numeric token.
struct NumericLeaf;

impl de::Visitor for NumericLeaf {
    type Value = Number;

    fn expecting() -> &'static str {
        "a numeric Tensor value"
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Number, E> {
        Ok(value.into())
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Number, E> {
        Ok(value.into())
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Number, E> {
        Ok(value.into())
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Number, E> {
        Ok(value.into())
    }
}

fn require_pair_end<E: de::Error>(pair: &de::Container) -> Result<(), E> {
    if pair.slot() == de::Slot::End {
        Ok(())
    } else {
        Err(E::custom("unexpected Tensor pair field"))
    }
}

impl<Txn: StorageContext> de::FromStream for Tensor<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let TensorReader { schema, contents } =
            TensorHeader::open(decoder).await?.resolve(decoder).await?;

        let dtype = schema.dtype;

        // Erase the decoder type once before branching into the native dtypes.
        // This keeps the decoder's polling frame out of each storage future.
        let tensor = match contents {
            ReadContents::Sparse(reader) => {
                let axis = reader.axis;
                let shape = schema.shape.as_slice().into();
                let entries = stream::try_unfold(
                    (reader, schema, decoder),
                    |(mut reader, schema, decoder)| async move {
                        if let Some(entry) = reader
                            .next(&schema, decoder)
                            .await
                            .map_err(TCError::bad_request)?
                        {
                            Ok(Some((entry, (reader, schema, decoder))))
                        } else {
                            reader.finish(decoder).await.map_err(TCError::bad_request)?;
                            Ok(None)
                        }
                    },
                )
                .boxed();

                Self::from_sparse(&txn, dtype, shape, axis, entries).await
            }
            ReadContents::Dense(reader) => {
                let shape = schema.shape.into();
                let values =
                    stream::try_unfold((reader, decoder), |(mut reader, decoder)| async move {
                        if let Some(value) = reader
                            .next(dtype, decoder)
                            .await
                            .map_err(TCError::bad_request)?
                        {
                            Ok(Some((value, (reader, decoder))))
                        } else {
                            reader.finish(decoder).await.map_err(TCError::bad_request)?;
                            Ok(None)
                        }
                    })
                    .boxed();

                Self::from_dense(&txn, dtype, shape, values).await
            }
        };

        tensor.map_err(|error| de::Error::custom(txn.storage_error(error)))
    }
}

impl<Txn: StorageContext> Tensor<Txn> {
    /// Load semantic rows into a fresh Tensor using the declared layout.
    pub(crate) async fn from_rows(
        txn: &Txn,
        schema: Value,
        rows: impl futures::Stream<Item = TCResult<Value>> + Send,
    ) -> TCResult<Self> {
        let (dtype, shape, axis) = crate::TensorType.parse_schema(schema)?;
        match axis {
            Some(axis) => {
                let entries = rows.map(|row| sparse_row(row?));
                Self::from_sparse(txn, dtype, shape, axis, entries).await
            }
            None => {
                let values = dense_rows(shape.iter().product(), rows);
                Self::from_dense(txn, dtype, shape, values).await
            }
        }
    }

    /// Allocate a fresh dense literal from a pull-driven stream of numbers.
    pub async fn from_dense(
        txn: &Txn,
        dtype: NumberType,
        shape: Shape,
        values: impl futures::Stream<Item = TCResult<number_general::Number>> + Send,
    ) -> TCResult<Self> {
        let schema = TensorSchema::logical(dtype, shape, false)?;
        Ok(dtype_factory!(dtype, T => {
            TensorBase::<Txn, T>::from_values(txn, schema, values.and_then(|value| {
                std::future::ready(checked_value(value))
            })).await?
        }, dtype => return Err(TCError::bad_request(format!("unsupported Tensor dtype {dtype}")))))
    }

    /// Allocate a fresh sparse literal from ordered, unique, nonzero entries.
    pub async fn from_sparse(
        txn: &Txn,
        dtype: NumberType,
        shape: Shape,
        axis: usize,
        entries: impl futures::Stream<Item = TCResult<(Vec<u64>, number_general::Number)>> + Send,
    ) -> TCResult<Self> {
        let schema = TensorSchema::new(dtype, shape, Some(axis))?;
        Ok(dtype_factory!(dtype, T => {
            TensorBase::<Txn, T>::from_sparse_entries(txn, schema, entries.and_then(|(coord, value)| {
                std::future::ready(checked_value(value).map(|value| (coord, value)))
            })).await?
        }, dtype => return Err(TCError::bad_request(format!("unsupported Tensor dtype {dtype}")))))
    }
}

fn dense_rows<'a>(
    remaining: u64,
    rows: impl futures::Stream<Item = TCResult<Value>> + Send + 'a,
) -> impl futures::Stream<Item = TCResult<Number>> + Send + 'a {
    stream::try_unfold(
        (rows.boxed(), remaining),
        |(mut rows, mut remaining)| async move {
            if let Some(row) = rows.try_next().await? {
                take_dense(&mut remaining)?;
                Ok(Some((row_number(row)?, (rows, remaining))))
            } else if remaining == 0 {
                Ok(None)
            } else {
                Err(TCError::bad_request("incomplete dense Tensor contents"))
            }
        },
    )
}

fn row_number(value: Value) -> TCResult<Number> {
    match value {
        Value::Number(value) => Ok(value),
        Value::Tuple(pair) => match pair.as_slice() {
            [Value::Number(re), Value::Number(im)] => complex_value(*re, *im),
            _ => Err(TCError::bad_request("expected numeric Tensor value")),
        },
        _ => Err(TCError::bad_request("expected numeric Tensor value")),
    }
}

fn sparse_row(row: Value) -> TCResult<(Vec<u64>, Number)> {
    let Value::Tuple(fields) = row else {
        return Err(TCError::bad_request("expected sparse [coordinate, value]"));
    };

    let [Value::Tuple(coord), value]: [Value; 2] = fields
        .try_into()
        .map_err(|_| TCError::bad_request("expected sparse [coordinate, value]"))?
    else {
        return Err(TCError::bad_request("expected sparse coordinates"));
    };

    let coord = coord
        .into_iter()
        .map(|index| match index {
            Value::Number(index) => dimension(index),
            _ => Err(TCError::bad_request("expected a sparse coordinate index")),
        })
        .collect::<TCResult<_>>()?;
    Ok((coord, row_number(value)?))
}

pub(crate) fn encode_rows<'en, E: destream::en::Encoder<'en>>(
    schema: Value,
    rows: impl futures::Stream<Item = TCResult<Value>> + Send + 'en,
    encoder: E,
) -> Result<E::Ok, E::Error> {
    use destream::en::{Error, IntoStream};

    let (dtype, shape, axis) = crate::TensorType
        .parse_schema(schema)
        .map_err(E::Error::custom)?;
    let contents = if axis.is_some() {
        Contents::Sparse(rows.map(move |row| {
            let (coord, value) = sparse_row(row?)?;
            Ok((coord, cast_dense(dtype, value)?))
        }))
    } else {
        let values =
            dense_rows(shape.iter().product(), rows).map(move |value| cast_dense(dtype, value?));
        Contents::Dense(DenseBlocks::from_values(dtype, values).map_err(E::Error::custom)?)
    };

    (Schema::new(dtype, shape.into_vec(), axis), contents).into_stream(encoder)
}

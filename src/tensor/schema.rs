use fensor::{Layout, Shape};
use number_general::{Number, NumberClass};
use safecast::TryCastFrom;
use tc_error::{TCError, TCResult};
use tc_value::{NumberType, Value, ValueType};

pub(crate) const MAX_TENSOR_METADATA_RANK: usize = 4096;

const SPARSE_TAG: &str = "sparse";

/// Tensor dtype, shape, and optional last sparse axis for native storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSchema {
    native: fensor::TensorSchema,
    sparse_axis: Option<usize>,
}

impl TensorSchema {
    /// Omit the axis for dense storage; otherwise specify the last sparse dimension.
    /// Dense tensors allow rank zero. Nonempty shapes require positive dimensions.
    pub fn new(dtype: NumberType, shape: Shape, sparse_axis: Option<usize>) -> TCResult<Self> {
        let layout = sparse_axis.map_or(Layout::Dense, |axis| Layout::Sparse { axis: Some(axis) });
        Self::from_geometry(dtype, shape, layout)
    }

    pub(super) fn logical(dtype: NumberType, shape: Shape, sparse: bool) -> TCResult<Self> {
        let layout = if sparse {
            Layout::Sparse { axis: None }
        } else {
            Layout::Dense
        };

        Self::from_geometry(dtype, shape, layout)
    }

    /// Validate Collection metadata without allocating or inspecting native storage.
    pub(super) fn validate_geometry(shape: &[u64], layout: Layout) -> TCResult<Option<usize>> {
        if shape.len() > MAX_TENSOR_METADATA_RANK {
            return Err(TCError::bad_request(
                "Tensor schema exceeds the collection metadata rank bound",
            ));
        }

        let sparse_axis = match layout {
            Layout::Dense => None,
            Layout::Sparse { axis } => Some(sparse_axis(shape, axis)?),
        };

        if shape.contains(&0) {
            return Err(TCError::bad_request(
                "Collection Tensor requires positive dimensions",
            ));
        }

        Ok(sparse_axis)
    }

    pub(super) fn from_geometry(dtype: NumberType, shape: Shape, layout: Layout) -> TCResult<Self> {
        let sparse_axis = Self::validate_geometry(&shape, layout)?;
        Ok(Self {
            native: fensor::TensorSchema::new(dtype, shape)?,
            sparse_axis,
        })
    }

    pub(super) fn into_native(self) -> fensor::TensorSchema {
        self.native
    }

    pub fn dtype(&self) -> NumberType {
        self.native.dtype()
    }

    pub fn shape(&self) -> &[u64] {
        self.native.shape()
    }

    pub fn is_sparse(&self) -> bool {
        self.sparse_axis.is_some()
    }

    pub fn sparse_axis(&self) -> Option<usize> {
        self.sparse_axis
    }

    pub(super) fn native(&self) -> &fensor::TensorSchema {
        &self.native
    }

    pub(super) fn layout(&self) -> Layout {
        match self.sparse_axis {
            // The last axis is the native scalar-sparse default.
            Some(axis) => Layout::Sparse {
                axis: (axis + 1 < self.shape().len()).then_some(axis),
            },
            None => Layout::Dense,
        }
    }

    pub(super) fn into_default_sparse(mut self) -> Self {
        self.sparse_axis = self.shape().len().checked_sub(1);
        self
    }
}

impl TryFrom<Value> for TensorSchema {
    type Error = TCError;

    fn try_from(value: Value) -> TCResult<Self> {
        let (dtype, shape, axis) = crate::TensorType.parse_schema(value)?;
        Self::new(dtype, shape, axis)
    }
}

impl crate::TensorType {
    /// Parse the logical descriptor independently of the host's enabled storage dtypes.
    pub fn parse_schema(self, value: Value) -> TCResult<(NumberType, Shape, Option<usize>)> {
        let Value::Tuple(fields) = value else {
            return Err(TCError::bad_request("expected Tensor schema fields"));
        };

        if !(2..=3).contains(&fields.len()) {
            return Err(TCError::bad_request(
                "Tensor schema requires dtype, shape, and an optional sparse storage setting",
            ));
        }

        let mut fields = fields.into_iter();
        let dtype = dtype(fields.next().expect("schema arity"))?;

        let Some(Value::Tuple(shape)) = fields.next() else {
            return Err(TCError::bad_request("expected Tensor shape"));
        };

        let shape: Shape = shape
            .into_iter()
            .map(|dim| match dim {
                Value::Number(value) => dimension(value),
                _ => Err(TCError::bad_request("expected a Tensor dimension")),
            })
            .collect::<TCResult<_>>()?;

        let sparse_axis = match fields.next() {
            None => None,
            Some(Value::String(tag)) if tag.as_str() == SPARSE_TAG => {
                Some(sparse_axis(&shape, None)?)
            }
            Some(Value::Number(axis)) => Some(sparse_axis(
                &shape,
                Some(usize::try_from(dimension(axis)?).map_err(TCError::bad_request)?),
            )?),
            _ => {
                return Err(TCError::bad_request(
                    "expected 'sparse' or a Tensor sparse axis",
                ));
            }
        };

        validate_dtype(dtype)?;
        tensor_size(&shape)?;
        Ok((dtype, shape, sparse_axis))
    }
}

pub(super) fn sparse_axis(shape: &[u64], axis: Option<usize>) -> TCResult<usize> {
    axis.or_else(|| shape.len().checked_sub(1))
        .filter(|axis| *axis < shape.len())
        .ok_or_else(|| TCError::bad_request("sparse axis out of bounds"))
}

pub(super) fn validate_dtype(dtype: NumberType) -> TCResult<()> {
    match dtype {
        NumberType::Int(
            number_general::IntType::I8
            | number_general::IntType::I16
            | number_general::IntType::I32
            | number_general::IntType::I64,
        )
        | NumberType::UInt(
            number_general::UIntType::U8
            | number_general::UIntType::U16
            | number_general::UIntType::U32
            | number_general::UIntType::U64,
        )
        | NumberType::Float(number_general::FloatType::F32 | number_general::FloatType::F64)
        | NumberType::Complex(
            number_general::ComplexType::C32 | number_general::ComplexType::C64,
        ) => Ok(()),
        _ => Err(TCError::bad_request("unsupported Tensor dtype")),
    }
}

/// Validate the logical shape and return the number of elements.
pub(super) fn tensor_size(shape: &[u64]) -> TCResult<u64> {
    if shape.len() > MAX_TENSOR_METADATA_RANK {
        return Err(TCError::bad_request("too many Tensor dimensions"));
    }

    if shape.contains(&0) {
        return Err(TCError::bad_request("Tensor requires nonzero dimensions"));
    }

    shape.iter().try_fold(1u64, |size, dim| {
        size.checked_mul(*dim)
            .ok_or_else(|| TCError::bad_request("Tensor logical size exceeds u64"))
    })
}

pub(super) fn dtype(value: Value) -> TCResult<NumberType> {
    match ValueType::opt_cast_from(value) {
        Some(ValueType::Number(dtype)) => Ok(dtype),
        _ => Err(TCError::bad_request("unsupported Tensor dtype path")),
    }
}

pub(super) fn dimension(value: Number) -> TCResult<u64> {
    match value {
        Number::UInt(value) => Ok(u64::from(value)),
        Number::Int(value) => u64::try_from(i64::from(value)).map_err(TCError::bad_request),
        _ => Err(TCError::bad_request(
            "expected an unsigned integer dimension",
        )),
    }
}

pub(super) fn complex_value(re: Number, im: Number) -> TCResult<Number> {
    let component = |number| {
        if !matches!(number, Number::Float(_) | Number::Int(_) | Number::UInt(_)) {
            return Err(TCError::bad_request("expected a real Tensor component"));
        }

        number_general::FloatType::F64
            .try_cast(number)
            .map(f64::from)
            .map_err(TCError::bad_request)
    };

    Ok(Number::from([component(re)?, component(im)?]))
}

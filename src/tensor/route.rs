//! Select each Tensor route once; operation families own terminal handlers.

use number_general::Number;
use pathlink::PathSegment;
use tc_error::{TCError, TCResult};
use tc_ir::Map;
use tc_value::{NumberType, Value, number_type_path};

use super::{
    AxisRange, Range, Shape as TensorShape, Tensor, TensorAccess, TensorBase, TensorSchema,
    checked_value,
};
use crate::{Collection, CollectionState, StorageContext};

// Generate concrete borrowing handlers; argument policy stays at this boundary.
macro_rules! unary_handler {
    ($($(#[$attr:meta])* $handler:ident => $method:ident),* $(,)?) => {
        $($(#[$attr])*
        struct $handler<'a, Txn: StorageContext>(&'a Tensor<Txn>);

        $(#[$attr])*
        impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
            for $handler<'a, Txn>
        {
            fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
            where
                'txn: 'a,
            {
                Some(Box::new(move |txn, params| {
                    Box::pin(async move {
                        no_parameters(&params)?;
                        Ok(state(self.0.$method(txn.id()).await?))
                    })
                }))
            }
        })*
    };
}

mod binary;
mod reduce;
mod transform;

struct Root<'a, Txn: StorageContext>(&'a Tensor<Txn>);
struct Dtype<'a, Txn: StorageContext>(&'a Tensor<Txn>);
struct Shape<'a, Txn: StorageContext>(&'a Tensor<Txn>);
struct Size<'a, Txn: StorageContext>(&'a Tensor<Txn>);
struct Ndim<'a, Txn: StorageContext>(&'a Tensor<Txn>);

macro_rules! tensor_routes {
    (
        unary { $($(#[$attr:meta])* $unary_path:literal => $unary:ident($unary_method:ident),)* }
        binary { $($binary_path:literal => $binary:ident($binary_method:ident, $scalar:ident),)* }
        reduce { $($reduce_path:literal => $reduce:ident($reduce_method:ident),)* }
        other { $($path:literal => $handler:path,)* }
    ) => {
        unary_handler! { $($(#[$attr])* $unary => $unary_method,)* }
        binary::binary_handler! { $($binary => $binary_method, $scalar;)* }
        reduce::reduce_handler! { $($reduce => $reduce_method,)* }

        impl<S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Route<S> for Tensor<Txn> {
            fn route<'a>(
                &'a self,
                path: &[PathSegment],
            ) -> Option<Box<dyn tc_ir::Handler<'a, S> + 'a>> {
                match path {
                    [] => Some(Box::new(Root(self))),
                    [segment] => match segment.as_str() {
                        $($(#[$attr])* $unary_path => Some(Box::new($unary(self))),)*
                        $($binary_path => Some(Box::new($binary(self))),)*
                        $($reduce_path => Some(Box::new($reduce(self))),)*
                        $($path => Some(Box::new($handler(self))),)*
                        _ => None,
                    },
                    _ => None,
                }
            }
        }
    };
}

tensor_routes! {
    unary {
        "not" => Not(not),
        "abs" => Abs(abs),
        "exp" => Exp(exp),
        "ln" => Ln(ln),
        "round" => Round(round),
        "sin" => Sin(sin),
        "asin" => Asin(asin),
        "sinh" => Sinh(sinh),
        "cos" => Cos(cos),
        "acos" => Acos(acos),
        "cosh" => Cosh(cosh),
        "tan" => Tan(tan),
        "atan" => Atan(atan),
        "tanh" => Tanh(tanh),
        "is_nan" => IsNan(is_nan),
        "is_inf" => IsInf(is_inf),
        "mt" => Mt(mt),
        "diag" => Diag(diag),
        #[cfg(feature = "complex")]
        "conj" => Conj(conj),
        #[cfg(feature = "complex")]
        "re" => Re(re),
        #[cfg(feature = "complex")]
        "im" => Im(im),
        #[cfg(feature = "complex")]
        "angle" => Angle(angle),
        #[cfg(feature = "complex")]
        "mh" => Mh(mh),
        #[cfg(feature = "complex")]
        "fft" => Fft(fft),
        #[cfg(feature = "complex")]
        "ifft" => Ifft(ifft),
        #[cfg(feature = "complex")]
        "fft2" => Fft2(fft2),
        #[cfg(feature = "complex")]
        "ifft2" => Ifft2(ifft2),
    }
    binary {
        "add" => Add(add, add_scalar),
        "sub" => Sub(sub, sub_scalar),
        "mul" => Mul(mul, mul_scalar),
        "div" => Div(div, div_scalar),
        "pow" => Pow(pow, pow_scalar),
        "rem" => Rem(rem, rem_scalar),
        "log" => Log(log, log_scalar),
        "eq" => Eq(eq, eq_scalar),
        "ne" => Ne(ne, ne_scalar),
        "gt" => Gt(gt, gt_scalar),
        "ge" => Ge(ge, ge_scalar),
        "lt" => Lt(lt, lt_scalar),
        "le" => Le(le, le_scalar),
        "and" => And(and, and_scalar),
        "or" => Or(or, or_scalar),
        "xor" => Xor(xor, xor_scalar),
    }
    reduce {
        "sum" => Sum(sum),
        "product" => Product(product),
        "min" => Min(min),
        "max" => Max(max),
        "mean" => Mean(mean),
        "norm" => Norm(norm),
        "std" => Std(std),
    }
    other {
        "dtype" => Dtype,
        "shape" => Shape,
        "size" => Size,
        "ndim" => Ndim,
        "matmul" => transform::Matmul,
        "reshape" => transform::Reshape,
        "broadcast" => transform::Broadcast,
        "expand_dims" => transform::ExpandDims,
        "squeeze" => transform::Squeeze,
        "flip" => transform::Flip,
        "cast" => transform::Cast,
        "transpose" => transform::Transpose,
        "all" => reduce::All,
        "any" => reduce::Any,
        "cond" => binary::Cond,
        "broadcast_reduce" => reduce::BroadcastReduce,
        "copy" => transform::Copy,
        "as_dense" => transform::AsDense,
    }
}

fn state<S: CollectionState>(tensor: Tensor<S::Txn>) -> S {
    S::from(Collection::Tensor(tensor))
}

fn parameter<S: CollectionState>(params: &mut Map<S>, name: &str) -> TCResult<S> {
    params
        .remove(name)
        .ok_or_else(|| TCError::bad_request(format!("missing Tensor parameter {name}")))
}

fn optional<S: CollectionState>(params: &mut Map<S>, name: &str) -> Option<S> {
    params.remove(name).filter(|value| !value.is_none())
}

fn no_parameters<S>(params: &Map<S>) -> TCResult<()> {
    if let Some(name) = params.keys().next() {
        return Err(TCError::bad_request(format!(
            "unexpected Tensor parameter {name}"
        )));
    }

    Ok(())
}

fn shape<S: CollectionState>(state: S) -> TCResult<TensorShape> {
    state
        .into_tuple()?
        .into_iter()
        .map(|value| match value.into_value()? {
            Value::Number(number) => super::schema::dimension(number),
            _ => Err(TCError::bad_request("expected a Tensor dimension")),
        })
        .collect()
}

fn axes<S: CollectionState>(state: S) -> TCResult<Vec<usize>> {
    if let Some(number) = state.as_number() {
        return Ok(vec![
            usize::try_from(super::schema::dimension(number)?).map_err(TCError::bad_request)?,
        ]);
    }

    shape(state)?
        .into_iter()
        .map(|axis| usize::try_from(axis).map_err(TCError::bad_request))
        .collect()
}

fn range<S: CollectionState>(state: S, shape: &[u64]) -> TCResult<Range> {
    if state.is_none() {
        return Ok(shape.iter().map(|&dim| AxisRange::In(0, dim, 1)).collect());
    }

    let values = state.into_tuple()?;
    if values.len() != shape.len() {
        return Err(TCError::bad_request("Tensor selection rank mismatch"));
    }

    values
        .into_iter()
        .zip(shape)
        .map(|(value, &dim)| {
            if value.is_none() {
                return Ok(AxisRange::In(0, dim, 1));
            }

            if let Some(number) = value.as_number() {
                let coord = super::schema::dimension(number)?;
                if coord >= dim {
                    return Err(TCError::bad_request("Tensor coordinate out of bounds"));
                }

                return Ok(AxisRange::At(coord));
            }

            let fields = value.into_tuple()?;
            if fields.is_empty() || fields.len() > 3 {
                return Err(TCError::bad_request("expected [start, stop, step]"));
            }

            let mut numbers = fields.into_iter().map(|value| match value.into_value()? {
                Value::Number(number) => super::schema::dimension(number),
                _ => Err(TCError::bad_request("expected unsigned range component")),
            });

            let start = numbers.next().expect("nonempty")?;
            let stop = numbers.next().transpose()?.unwrap_or(dim);
            let step = numbers.next().transpose()?.unwrap_or(1);
            if step == 0 || start > stop || stop > dim {
                return Err(TCError::bad_request("invalid Tensor range"));
            }

            Ok(AxisRange::In(start, stop, step))
        })
        .collect()
}

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Root<'a, Txn>
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let key = S::from(key);
                if key.is_none() {
                    return Ok(state(self.0.clone().into_read_only()));
                }

                let range = range(key, self.0.shape())?;
                if range.iter().all(|axis| matches!(axis, AxisRange::At(_))) {
                    let coord: Vec<u64> = range
                        .iter()
                        .map(|axis| match axis {
                            AxisRange::At(coord) => *coord,
                            _ => unreachable!(),
                        })
                        .collect();

                    return Ok(S::from(Value::Number(
                        self.0.read_value(txn.id(), &coord).await?,
                    )));
                }

                Ok(state(self.0.clone().slice(range)?))
            })
        }))
    }

    fn put<'txn>(self: Box<Self>) -> Option<tc_ir::PutHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, value| {
            Box::pin(async move {
                let range = range(S::from(key), self.0.shape())?;
                if let Some(number) = value.as_number() {
                    if range.iter().all(|axis| matches!(axis, AxisRange::At(_))) {
                        let coord: Vec<u64> = range
                            .iter()
                            .map(|axis| match axis {
                                AxisRange::At(coord) => *coord,
                                _ => unreachable!(),
                            })
                            .collect();

                        return self.0.write_value(txn, &coord, number).await;
                    }

                    return self.0.fill_range(txn, range, number).await;
                }

                self.0
                    .write_tensor_range(txn, range, value.into_tensor()?)
                    .await
            })
        }))
    }

    fn delete<'txn>(self: Box<Self>) -> Option<tc_ir::DeleteHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let range = range(S::from(key), self.0.shape())?;
                if range.iter().all(|axis| matches!(axis, AxisRange::At(_))) {
                    let coord: Vec<u64> = range
                        .iter()
                        .map(|axis| match axis {
                            AxisRange::At(coord) => *coord,
                            _ => unreachable!(),
                        })
                        .collect();

                    self.0.write_value(txn, &coord, Number::from(0u8)).await
                } else {
                    self.0.fill_range(txn, range, Number::from(0u8)).await
                }
            })
        }))
    }
}

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Dtype<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(async move {
                let _ = (txn, params);
                Ok(S::from(Value::String(
                    number_type_path(&self.0.number_type()).to_string(),
                )))
            })
        }))
    }
}

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Shape<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(async move {
                let _ = (txn, params);
                Ok(S::from(Value::Tuple(
                    self.0.shape().iter().copied().map(Value::from).collect(),
                )))
            })
        }))
    }
}

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Size<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(async move {
                let _ = (txn, params);
                Ok(S::from(Value::from(self.0.size()?)))
            })
        }))
    }
}

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Ndim<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, params| {
            Box::pin(async move {
                let _ = (txn, params);
                Ok(S::from(Value::from(self.0.shape().len() as u64)))
            })
        }))
    }
}

impl<Txn: StorageContext> Tensor<Txn> {
    /// Construct a fresh Tensor from its native literal arguments.
    pub async fn from_literal<S: CollectionState<Txn = Txn>>(
        txn: &Txn,
        key: S,
        values: S,
    ) -> TCResult<Self> {
        let fields = key.into_tuple()?;
        if fields.len() != 2 {
            return Err(TCError::bad_request(
                "Tensor literal key must be [dtype, shape]",
            ));
        }

        let mut fields = fields.into_iter();
        let dtype = super::schema::dtype(fields.next().expect("literal arity").into_value()?)?;
        let dimensions = shape(fields.next().expect("literal arity"))?;
        let mut values = values.into_tuple()?.into_iter();
        let count = values.len() as u64;
        let first = values.next().map(S::into_value).transpose()?;
        let sparse = first.as_ref().is_none_or(|value| {
            matches!(value, Value::Tuple(pair) if matches!(pair.first(), Some(Value::Tuple(_))))
        });

        let schema = TensorSchema::logical(dtype, dimensions, sparse)?;
        if !sparse && count != schema.native().shape().iter().product::<u64>() {
            return Err(TCError::bad_request(
                "Tensor literal value count differs from shape",
            ));
        }

        let values = first.into_iter().map(S::from).chain(values);
        Ok(dtype_factory!(schema.dtype(), T => {
            if sparse {
                let entries = futures::stream::iter(values.map(|value| {
                    let fields = value.into_tuple()?;
                    if fields.len() != 2 {
                        return Err(TCError::bad_request("expected sparse [coordinate, value]"));
                    }

                    let mut fields = fields.into_iter();
                    let coord = shape(fields.next().expect("sparse entry arity"))?;
                    let value = fields.next().expect("sparse entry arity").into_value()?;
                    Ok((coord.into_vec(), checked_value::<T>(literal_number(value)?)?))
                }));

                TensorBase::<Txn, T>::from_sparse_entries::<TCError>(txn, schema, entries).await?
            } else {
                let values = futures::stream::iter(values.map(|value| {
                    let number = literal_number(value.into_value()?)?;
                    checked_value::<T>(number)
                }));

                TensorBase::<Txn, T>::from_values(txn, schema, values).await?
            }
        }, dtype => return Err(TCError::bad_request(format!("unsupported Tensor dtype {dtype}")))))
    }
}

fn literal_number(value: Value) -> TCResult<Number> {
    match value {
        Value::Number(number) => return Ok(number),
        Value::Tuple(pair) => {
            if let [Value::Number(re), Value::Number(im)] = pair.as_slice() {
                return super::complex_value(*re, *im);
            }
        }
        _ => {}
    }

    Err(TCError::bad_request("expected numeric Tensor value"))
}

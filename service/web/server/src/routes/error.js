export function errorHandler(err, req, res, next) {
  if (res.headersSent) {
    next(err)
    return
  }
  const error = err instanceof Error ? err : new Error(String(err))
  console.log(error.stack)
  res.status(Number.isInteger(err && err.statusCode) ? err.statusCode : 500).send(error.message)
}

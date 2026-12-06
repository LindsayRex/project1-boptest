import { WebSocketServer } from 'ws'
import messaging from '../lib/messaging'
import { isTest } from '../lib/boptestLib'

async function processRequest(request, ws) {
  let response = { 'responseid': undefined, 'responsedata': undefined }

  // A request must be a JSON object. JSON values such as null, numbers,
  // strings or nested arrays are rejected here instead of being dereferenced.
  if (request === null || typeof request !== 'object' || Array.isArray(request)) {
    response.responsedata = { "status": 400, "message": "Bad Request", "payload": "Each request must be a JSON object" }
    ws.send(JSON.stringify(response))

    return
  }

  const requestid = request.requestid
  const testid = request.testid
  const method = request.method
  const params = request.params

  response.responseid = requestid

  if (!(requestid && testid && method && params)
    || typeof testid !== 'string' || typeof method !== 'string') {
    response.responsedata = { "status": 400, "message": "Bad Request", "payload": "Missing required attributes" }
    ws.send(JSON.stringify(response))

    return
  }

  try {
    if (!await isTest(testid)) {
      response.responsedata = { "status": 400, "message": "Bad Request", "payload": `Testid '${testid}' is not a valid test` }
      ws.send(JSON.stringify(response))

      return
    }

    response.responsedata = await messaging.callWorkerMethod(testid, method, params)
    ws.send(JSON.stringify(response))
  } catch (e) {
    response.responsedata = { "status": 500, "message": "Internal Server Error", "payload": e instanceof Error ? e.message : String(e) }
    ws.send(JSON.stringify(response))
  }
}

async function onMessage(data, ws) {
  let parsedData = []

  try {
    parsedData = JSON.parse(data)
  } catch (e) {
    const responsedata = { "status": 400, "message": "Bad Request", "payload": "Invalid message syntax" }
    const response = { 'responseid': undefined, 'responsedata': responsedata }
    ws.send(JSON.stringify(response))

    return
  }

  // Ensure the data is contained within an array,
  // because clients are allowed to send multiple requests
  // in a single message.
  if (!Array.isArray(parsedData)) {
    parsedData = [parsedData]
  }

  for (let request of parsedData) {
    // processRequest is async: a rejection that is not handled here would
    // terminate the whole web process (unhandled promise rejection).
    processRequest(request, ws).catch((e) => console.error(e))
  }
}

export function createBoptestWS() {
  const wss = new WebSocketServer({ noServer: true })

  wss.on('connection', (ws) => {
    ws.on('message', (data) => {
      onMessage(data, ws)
    })

    ws.on('error', console.error)
  })

  return wss
}

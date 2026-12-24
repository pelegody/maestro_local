module.exports = async (kernel) => {
  // Pin a distinct fixed port per GPU instance. All four instances boot at
  // once and kernel.port() can hand them the same base, causing a probe/bind
  // race (Errno 98) that killed instances and shuffled URLs. GPU 2 → 42005.
  let port = 42005
  return {
    requires: {
      bundle: "ai",
    },
    daemon: true,
    run: [
      {
        method: "shell.run",
        params: {
          venv: "env",
          env: {
            SERVER_PORT: port,
            CUDA_VISIBLE_DEVICES: "2",
            MAESTRO_INSTANCE_ID: "gpu2"
          },
          path: "app",
          message: [
            "python launch.py {{args.compile ? '--compile' : ''}}"
          ],
          on: [{
            "event": "/(http:\/\/[0-9.:]+)/",
            "done": true
          }]
        }
      },
      {
        method: "local.set",
        params: {
          url: "{{input.event[1]}}"
        }
      }
    ]
  }
}

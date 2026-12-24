module.exports = async (kernel) => {
  // The Maestro API in scheduler mode: one address for every user. It owns all eight
  // GPUs and starts Maestro workers on whichever GPUs each job asks for. It only needs
  // one visible GPU for its own (idle) CUDA context; workers share it without trouble.
  const gpus = "0,1,2,3,4,5,6,7"
  return {
    daemon: true,
    run: [
      {
        method: "shell.run",
        params: {
          venv: "env",
          env: {
            SERVER_PORT: 42002,
            MAESTRO_INSTANCE_ID: "sched",
            MAESTRO_SCHEDULER: "1",
            MAESTRO_SCHED_GPUS: gpus,
            CUDA_VISIBLE_DEVICES: "0",
            // Driver userspace (595.112) is newer than the loaded kernel module; NVML needs the matching lib.
            LD_LIBRARY_PATH: "/home/astera/nvml-595.71.05/lib",
            PINOKIO_SHARE_LOCAL: "true"
          },
          path: "app",
          message: [
            "python launch.py"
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

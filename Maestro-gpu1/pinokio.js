const path = require('path')
module.exports = {
  version: "8.0",
  title: "Maestro (GPU 1)",
  description: "Maestro instance pinned to GPU 1. Shares weights + venv with the primary Maestro app.",
  icon: "maestro_simplified_icon_alpha.png",
  menu: async (kernel, info) => {
    let installed = info.exists("app/env")
    let running = { start: info.running("start.js") }
    if (installed) {
      if (running.start) {
        let local = info.local("start.js")
        if (local && local.url) {
          return [
            { default: true, icon: "fa-solid fa-rocket", text: "Open Web UI", href: local.url },
            { icon: "fa-solid fa-rocket", text: "Open Classic UI", href: local.url + "/classic" },
            { icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" }
          ]
        } else {
          return [{ icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" }]
        }
      } else {
        return [
          { icon: "fa-solid fa-power-off", text: "Start", href: "start.js" },
          { icon: "fa-solid fa-power-off", text: "Advanced", menu: [
            { icon: "fa-solid fa-power-off", text: "Compiled (Faster but may not work)", href: "start.js", params: { compile: true } }
          ]}
        ]
      }
    } else {
      return [{ default: true, icon: "fa-solid fa-triangle-exclamation", text: "Primary Maestro app not installed", href: "start.js" }]
    }
  }
}

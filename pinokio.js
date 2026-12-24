module.exports = {
  version: "8.0",
  title: "Maestro GPU Scheduler",
  description: "One address for all users: choose GPUs, queue jobs, see who is using what. Runs Maestro workers on the chosen GPUs.",
  menu: async (kernel, info) => {
    if (!info.exists("app/env")) {
      return [{ icon: "fa-solid fa-triangle-exclamation", text: "Primary Maestro app not installed", href: "start.js" }]
    }
    if (info.running("start.js")) {
      const local = info.local("start.js")
      const items = []
      if (local && local.url) {
        items.push({ default: true, icon: "fa-solid fa-gauge", text: "Open GPU Dashboard", href: local.url + "/gpus" },
          { icon: "fa-solid fa-rocket", text: "Open Maestro UI", href: local.url })
      }
      items.push({ icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" })
      return items
    }
    return [{ default: true, icon: "fa-solid fa-power-off", text: "Start", href: "start.js" }]
  }
}

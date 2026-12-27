"use strict";

(() => {
  const dialog = document.getElementById("wechat-dialog");
  const invite = document.getElementById("wechat-invite");
  const until = Date.parse(dialog.dataset.expires);
  const entryPoints = document.querySelectorAll("[data-wechat-invite], [data-show-wechat]");
  const groupLink = document.getElementById("wechat-go");
  const destination = invite.href;
  let timer;
  function refresh() {
    clearTimeout(timer);
    const remaining = until - Date.now();
    const expired = !(remaining > 0);
    for (const item of entryPoints) item.hidden = expired;
    document.getElementById("wechat-current").hidden = expired;
    document.getElementById("wechat-expired").hidden = !expired;
    dialog.setAttribute("aria-describedby", expired ? "wechat-expired" : "wechat-help");
    for (const link of [invite, groupLink]) {
      if (expired) link.removeAttribute("href");
      else link.href = destination;
    }
    if (!expired) timer = setTimeout(refresh, Math.min(remaining, 2147483647));
  }
  function showGroup() {
    if (dialog.open) return;
    refresh();
    document.getElementById("main-film").pause();
    dialog.showModal();
  }
  document.querySelectorAll("[data-show-wechat]").forEach(button => {
    button.addEventListener("click", showGroup);
  });
  document.getElementById("close-wechat").onclick = () => dialog.close();
  dialog.addEventListener("click", e => {
    if (e.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) dialog.close();
  });
  // A link to #wechat opens just the invitation, without starting the opening film.
  const route = () => {
    if (location.hash === "#wechat") showGroup();
  };
  dialog.addEventListener("close", () => {
    if (location.hash === "#wechat") history.replaceState(history.state, "", location.pathname + location.search);
  });
  window.addEventListener("hashchange", route);
  window.addEventListener("pageshow", refresh);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  refresh();
  route();
})();

"use strict";

(() => {
  // Match the chapter markers in the downloadable film.
  const chapters = [
    { at: 0,  title: "Paidex", action: "Browse demos", section: "demos" },
    { at: 8,  title: "Pretraining", action: "Explore data", section: "data" },
    { at: 12, title: "Dense interaction captions", action: "View captions", section: "method" },
    { at: 22, title: "Instruction following", action: "Compare hands", section: "paired-test" },
    { at: 30, title: "10 demos vs. 50 demos + RL", action: "Compare results", suite: "real" },
    { at: 43, title: "HandsOn", action: "See results", suite: "hands" },
    { at: 48, title: "Bench2Dex", action: "See results", suite: "bench" },
    { at: 52, title: "DexJoCo-X", action: "Results by hand", suite: "dex", breakdown: true },
    { at: 60, title: "Real-world demonstrations", action: "Browse demos", section: "demos" },
    { at: 85, title: "Primotion", action: "Cite Paidex", section: "citation" },
  ];
  const byId = id => document.getElementById(id);
  const panel = byId("project-film");
  const main = byId("main");
  const header = document.querySelector("header");
  const theme = document.querySelector('meta[name="theme-color"]');
  function updateHeader(overFilm) {
    header.classList.toggle("over-film", overFilm);
    theme.content = overFilm ? "#141311" : "#fcfaf6";
  }
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const report = byId("report-film");
  const select = byId("movie-story");
  const visit = byId("movie-visit");
  const sound = byId("film-sound");
  const toggle = byId("film-toggle");
  const seek = byId("film-seek");
  const tip = byId("film-tip");
  const subtitles = byId("film-subtitles");
  const length = Number(seek.max);
  const pad = n => String(Math.floor(n)).padStart(2, "0");
  const time = t => pad(t / 60) + ":" + pad(t % 60);
  const chapterAt = t => chapters.findLast(c => c.at <= t + 0.001) || chapters[0];
  let inView = false;
  let wantsPlay = false;
  let activeChapter = null;

  chapters.forEach(c => select.add(new Option(time(c.at) + "   " + c.title, String(c.at))));
  const marks = chapters.slice(1).map(c => {
    const pos = (c.at * 100 / length).toFixed(4) + "%";
    return "transparent calc(" + pos + " - 2px), #2c2927 calc(" + pos + " - 2px) calc(" + pos + " + 2px), transparent calc(" + pos + " + 2px)";
  });
  seek.style.setProperty("--marks", "linear-gradient(90deg," + marks.join(",") + ")");

  function syncTime() {
    const t = report.currentTime;
    const chapter = chapterAt(t);
    if (activeChapter !== chapter) {
      activeChapter = chapter;
      select.value = String(chapter.at);
      byId("chapter-name").textContent = chapter.at === 0 ? "Project film" : chapter.title;
      visit.textContent = chapter.action + " ↗";
      visit.setAttribute("aria-label", chapter.action);
      visit.title = chapter.action;
    }
    byId("film-clock").textContent = time(t) + " / " + time(length);
    seek.value = t;
    seek.style.setProperty("--pos", t * 100 / length + "%");
    seek.setAttribute("aria-valuetext", chapter.title + ", " + time(t) + " of " + time(length));
  }
  function syncSound() {
    const muted = report.muted;
    sound.classList.toggle("muted", muted);
    sound.title = muted ? "Unmute" : "Mute";
    sound.setAttribute("aria-label", sound.title + " project film");
  }
  function syncToggle() {
    toggle.querySelector("use").setAttribute("href", report.paused ? "#play" : "#pause");
    toggle.setAttribute("aria-label", report.paused ? "Play project film" : "Pause project film");
  }

  // Keep the opening silent while reading the project or inspecting a result.
  function canPlay() {
    return wantsPlay && !panel.hidden && inView && !document.hidden && !document.querySelector("dialog[open]");
  }
  async function syncPlayback() {
    if (!canPlay()) {
      report.pause();
      return;
    }
    if (!report.paused) return;
    try {
      await report.play();
    } catch (error) {
      if (error.name !== "NotAllowedError" || !canPlay() || report.muted) return;
      report.muted = true;
      syncSound();
      // If even muted playback is disallowed the transport remains available.
      report.play().catch(syncToggle);
    }
  }
  const scrollToPosition = top => window.scrollTo({
    top, behavior: reduceMotion.matches ? "instant" : "smooth"
  });
  let entering = false;
  async function enterProject() {
    if (entering || panel.hidden || (!document.fullscreenElement && panel.getBoundingClientRect().bottom <= header.offsetHeight + 1)) return;
    entering = true;
    wantsPlay = false;
    report.pause();
    tip.hidden = true;
    if (document.fullscreenElement === panel) {
      await document.exitFullscreen().catch(() => {});
    }
    if (report.webkitDisplayingFullscreen) report.webkitExitFullscreen?.();
    main.focus({ preventScroll: true });
    main.scrollIntoView({ block: "start", behavior: reduceMotion.matches ? "instant" : "smooth" });
    // Ignore the remainder of the same trackpad gesture during the handoff.
    window.setTimeout(() => { entering = false; }, 850);
  }
  function launch(chapter = chapters[0], manual = false) {
    entering = false;
    byId("main-film").pause();
    window.dropPreview?.();
    panel.hidden = false;
    if (!report.hasAttribute("src")) report.src = byId("save-film").href;
    report.muted = false;
    report.currentTime = chapter.at;
    wantsPlay = true;
    syncTime();
    syncSound();
    if (manual) {
      // Start with the click so the browser can play audio during the scroll.
      inView = true;
      scrollToPosition(0);
      toggle.focus({ preventScroll: true });
    }
    syncPlayback();
  }

  byId("enter-project").onclick = enterProject;
  // A chapter link leaves the film immediately, even while the page is scrolling.
  header.addEventListener("click", event => {
    if (event.target.closest('a[href^="#"]')) {
      wantsPlay = false;
      report.pause();
    }
  });
  panel.addEventListener("wheel", event => {
    if (event.ctrlKey || event.deltaY <= 0 || Math.abs(event.deltaX) >= event.deltaY) return;
    event.preventDefault();
    enterProject();
  }, { passive: false });
  let swipe;
  panel.addEventListener("touchstart", event => {
    swipe = event.touches.length === 1 && event.target !== seek ? event.touches[0] : null;
  }, { passive: true });
  panel.addEventListener("touchend", event => {
    const end = event.changedTouches[0];
    if (!swipe || !end) return;
    const dy = swipe.clientY - end.clientY;
    if (dy > 28 && dy > Math.abs(swipe.clientX - end.clientX)) enterProject();
    swipe = null;
  }, { passive: true });
  document.addEventListener("keydown", event => {
    if (panel.hidden || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
        document.querySelector("dialog[open]") || event.target.matches("select,input,textarea") || event.target.closest("header") ||
        panel.getBoundingClientRect().bottom < innerHeight * .5) return;
    if (event.key === "PageDown" || event.key === "ArrowDown") {
      event.preventDefault();
      enterProject();
    }
  });

  function togglePlayback() {
    wantsPlay = report.paused;
    syncPlayback();
  }
  toggle.onclick = report.onclick = togglePlayback;
  sound.onclick = () => {
    report.muted = !report.muted;
    if (!report.muted && report.paused) {
      wantsPlay = true;
      syncPlayback();
    }
  };
  subtitles.onchange = () => {
    for (const track of report.textTracks) {
      if (track.kind === "subtitles") track.mode = track.language === subtitles.value ? "showing" : "disabled";
    }
    subtitles.parentElement.classList.toggle("active", !!subtitles.value);
  };
  select.onchange = () => {
    report.currentTime = Number(select.value);
    wantsPlay = true;
    syncTime();
    syncPlayback();
  };
  seek.oninput = () => {
    report.currentTime = Number(seek.value);
    syncTime();
  };
  seek.onkeydown = e => {
    if (!["PageUp", "PageDown"].includes(e.key)) return;
    e.preventDefault();
    const next = select.selectedIndex + (e.key === "PageDown" ? 1 : -1);
    if (chapters[next]) {
      report.currentTime = chapters[next].at;
      syncTime();
    }
  };
  seek.onpointermove = e => {
    if (e.pointerType !== "mouse") return;
    const rect = seek.getBoundingClientRect();
    const x = Math.min(rect.width, Math.max(0, e.clientX - rect.left));
    const chapter = chapterAt(x * length / rect.width);
    tip.textContent = time(chapter.at) + "  " + chapter.title;
    tip.hidden = false;
    const margin = tip.offsetWidth / 2;
    tip.style.left = Math.min(rect.width - margin, Math.max(margin, x)) + "px";
  };
  seek.onpointerleave = () => { tip.hidden = true; };
  byId("expand-film").onclick = async () => {
    if (document.fullscreenElement) return document.exitFullscreen();
    if (panel.requestFullscreen) {
      try { await panel.requestFullscreen(); return; } catch {}
    }
    report.webkitEnterFullscreen?.();
  };
  document.addEventListener("fullscreenchange", () => {
    byId("expand-film").setAttribute("aria-label", document.fullscreenElement === panel ? "Exit full screen" : "Expand project film");
  });
  byId("open-overview").onclick = byId("replay-film").onclick = () => launch(chapters[0], true);
  visit.onclick = async () => {
    const { section, suite, breakdown } = chapters[select.selectedIndex];
    wantsPlay = false;
    report.pause();
    if (document.fullscreenElement === panel) await document.exitFullscreen();
    const card = suite === "real" ? document.querySelector("#scoreboard .budget-study")
      : suite && document.querySelector('#scoreboard [data-suite="' + suite + '"]');
    if (card) {
      card.click();
      if (breakdown) document.querySelector('#result-inspector [data-choice="1"]')?.click();
    } else {
      byId(section || "results").scrollIntoView({ block: "start" });
    }
  };
  report.onvolumechange = syncSound;
  report.onplay = report.onpause = syncToggle;
  report.ontimeupdate = report.onseeked = syncTime;
  report.onended = enterProject;
  new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= 0.6;
    updateHeader(inView && !panel.hidden);
    syncPlayback();
  }, { threshold: 0.6 }).observe(panel);
  document.addEventListener("visibilitychange", syncPlayback);
  const observeDialogs = new MutationObserver(syncPlayback);
  document.querySelectorAll("dialog").forEach(dialog => observeDialogs.observe(dialog, { attributes: true, attributeFilter: ["open"] }));

  const query = new URLSearchParams(location.search);
  const filmLink = query.get("film") === "1";
  const home = !["film", "clip", "segment"].some(key => query.has(key));
  panel.hidden = !((filmLink || home) && (!location.hash || location.hash === "#project-film"));
  updateHeader(!panel.hidden);
  if (!panel.hidden) {
    launch(filmLink ? chapters.find(c => c.at === Number(query.get("t"))) : chapters[0]);
    // A reload starts with the film. Back/Forward and shared section links keep their position.
    if (performance.getEntriesByType("navigation")[0]?.type === "reload") {
      window.addEventListener("pageshow", () => requestAnimationFrame(() => {
        if (wantsPlay && !location.hash) window.scrollTo({ top: 0, behavior: "instant" });
      }), { once: true });
    }
  }
})();

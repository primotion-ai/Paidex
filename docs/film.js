"use strict";

(() => {
  // Match the chapter markers in the downloadable film.
  const chapters = [
    { at: 0,  title: "Paidex", action: "Browse demos", section: "demos" },
    { at: 8,  title: "Pretraining", action: "Explore data", section: "data" },
    { at: 12, title: "Dense interaction captions", action: "View captions", section: "method" },
    { at: 22, title: "Instruction following", action: "Compare hands", section: "paired-test" },
    { at: 30, title: "Ten demonstrations per task", action: "See results", suite: "real", breakdown: true },
    { at: 43, title: "HandsOn", action: "See results", suite: "hands" },
    { at: 48, title: "Bench2Dex", action: "See results", suite: "bench" },
    { at: 52, title: "DexJoCo-X", action: "Results by hand", suite: "dex", breakdown: true },
    { at: 60, title: "Real-world demonstrations", action: "Browse demos", section: "demos" },
    { at: 85, title: "Primotion", action: "Cite Paidex", section: "citation" },
  ];
  const report = document.getElementById("report-film");
  const panel = document.getElementById("project-film");
  const select = document.getElementById("movie-story");
  const visit = document.getElementById("movie-visit");
  const open = document.getElementById("open-overview");
  const source = document.getElementById("save-film").href;
  // Keep playback independent of the data visualizations and the demo carousel.
  const pad = n => String(n).padStart(2, "0");
  chapters.forEach(({ at, title }) => {
    const stamp = pad(Math.floor(at / 60)) + ":" + pad(at % 60);
    select.add(new Option(stamp + "   " + title, String(at)));
  });

  function update(chapter) {
    select.value = String(chapter.at);
    visit.textContent = chapter.action + " ↗";
  }
  function readTime() {
    if (report.seeking || !panel.open) return;
    const chapter = chapters.findLast(({ at }) => at <= report.currentTime + 0.001);
    if (chapter && chapter.at !== Number(select.value)) update(chapter);
  }
  function launch(autoplay = false, chapter = chapters[0]) {
    if (panel.open) return;
    document.getElementById("main-film").pause();
    window.dropPreview?.();
    panel.showModal();
    // Only a direct link starts automatically. Keep that playback silent until unmuted.
    report.muted = autoplay;
    report.src = source;
    if (chapter.at) report.currentTime = chapter.at;
    update(chapter);
    report.play().catch(() => {});
  }
  select.onchange = () => {
    const chapter = chapters[select.selectedIndex];
    report.currentTime = chapter.at;
    update(chapter);
    report.play().catch(() => {});
  };
  report.ontimeupdate = readTime;
  report.onseeked = readTime;
  open.onclick = () => launch();
  document.getElementById("exit-film").onclick = () => panel.close();
  panel.onclick = e => { if (e.target === panel) panel.close(); };
  panel.addEventListener("close", () => {
    report.pause();
    report.removeAttribute("src");
    report.load();
  });
  visit.onclick = () => {
    const { section, suite, breakdown } = chapters[select.selectedIndex];
    panel.close();
    const card = suite && document.querySelector('#scoreboard [data-suite="' + suite + '"]');
    if (card) {
      card.click();
      if (breakdown) document.querySelector('#result-inspector [data-choice="1"]')?.click();
    } else {
      document.getElementById(section || "results").scrollIntoView({ block: "start" });
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && panel.open) report.pause();
  });
  const query = new URLSearchParams(location.search);
  if (query.get("film") === "1") {
    const chapter = chapters.find(({ at }) => at === Number(query.get("t")));
    launch(true, chapter);
  }
})();

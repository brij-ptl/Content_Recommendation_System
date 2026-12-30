"use strict";

const API_BASE = "http://127.0.0.1:4001";
const MAX_REFERENCE_TITLES = 15;

const MOODS = [
  "Emotional",
  "Romantic",
  "Dark and mysterious",
  "Suspenseful",
  "Mind-bending",
  "Inspirational",
  "Light-hearted",
  "Philosophical",
  "Action-packed",
  "Deep and emotional",
];

const THEMES = [
  "Time travel",
  "Space exploration",
  "Survival",
  "Crime investigation",
  "Revenge",
  "Family relationships",
  "Friendship",
  "Psychological manipulation",
  "Artificial intelligence",
  "Historical events",
];

const state = {
  preferenceMode: "title_based", // "title_based" | "manual"
  referenceTitles: [],           // Array of full title records
  tasteProfile: null,
  genresList: [],
  countriesList: [],
  searchDebounceTimer: null,
  explorerSearchTimer: null,
  initialized: false,
  modelLoaded: false,
  isRecommending: false,
  explorer: {
    country: "",
    type: "",
    genre: "",
    year: "",
    search: "",
    sort: "title_asc",
    page: 1,
    pageSize: 15,
  },
};

const els = {
  views: document.querySelectorAll(".view"),
  exploreBtn: document.getElementById("explore-btn"),
  backHomeBtn: document.getElementById("back-home-btn"),

  statusBanner: document.getElementById("status-banner"),
  correctionBanner: document.getElementById("correction-banner"),

  modeTitleBtn: document.getElementById("mode-title-btn"),
  modeManualBtn: document.getElementById("mode-manual-btn"),
  modeTitlePanel: document.getElementById("mode-title-panel"),
  modeManualPanel: document.getElementById("mode-manual-panel"),

  searchInput: document.getElementById("search-input"),
  searchResults: document.getElementById("search-results"),
  disambiguationBox: document.getElementById("disambiguation-box"),
  disambiguationList: document.getElementById("disambiguation-list"),
  refCountLabel: document.getElementById("ref-count-label"),
  clearRefsBtn: document.getElementById("clear-refs-btn"),
  selectedChips: document.getElementById("selected-chips"),

  tasteProfilePanel: document.getElementById("taste-profile-panel"),
  tasteProfileContent: document.getElementById("taste-profile-content"),

  genreCountSelect: document.getElementById("genre-count-select"),
  dynamicGenresContainer: document.getElementById("dynamic-genres-container"),
  moodOptions: document.getElementById("mood-options"),
  themeOptions: document.getElementById("theme-options"),
  customThemeInput: document.getElementById("custom-theme-input"),
  prefLanguage: document.getElementById("pref-language"),

  settingsSection: document.getElementById("settings-section"),
  topKSelect: document.getElementById("top-k-select"),
  typeFilter: document.getElementById("type-filter"),
  countryMode: document.getElementById("country-mode"),
  specificCountryWrap: document.getElementById("specific-country-wrap"),
  countryFilter: document.getElementById("country-filter"),
  rankingStrategy: document.getElementById("ranking-strategy"),
  yearMin: document.getElementById("year-min"),
  yearMax: document.getElementById("year-max"),
  minSimilarity: document.getElementById("min-similarity"),
  recommendBtn: document.getElementById("recommend-btn"),

  loadingIndicator: document.getElementById("loading-indicator"),
  resultsSection: document.getElementById("results-section"),
  resultsSummary: document.getElementById("results-summary"),
  resultsList: document.getElementById("results-list"),

  explorerCountrySelect: document.getElementById("explorer-country-select"),
  explorerStats: document.getElementById("explorer-stats"),
  explorerCountryHeading: document.getElementById("explorer-country-heading"),
  statTotal: document.getElementById("stat-total"),
  statMovies: document.getElementById("stat-movies"),
  statTv: document.getElementById("stat-tv"),
  statGenres: document.getElementById("stat-genres"),
  explorerFilters: document.getElementById("explorer-filters"),
  typeToggleBtns: document.querySelectorAll(".toggle-btn"),
  explorerSearch: document.getElementById("explorer-search"),
  explorerGenre: document.getElementById("explorer-genre"),
  explorerYear: document.getElementById("explorer-year"),
  explorerSort: document.getElementById("explorer-sort"),
  explorerListSection: document.getElementById("explorer-list-section"),
  explorerCountSummary: document.getElementById("explorer-count-summary"),
  explorerTitleList: document.getElementById("explorer-title-list"),
  explorerPagination: document.getElementById("explorer-pagination"),
  explorerLoading: document.getElementById("explorer-loading"),

  modelInfoOutput: document.getElementById("model-info-output"),
};

function escapeHtml(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showBanner(msg) {
  els.statusBanner.textContent = msg;
  els.statusBanner.classList.remove("hidden");
}

function showCorrection(msg) {
  els.correctionBanner.textContent = msg;
  els.correctionBanner.classList.remove("hidden");
}

function clearBanners() {
  els.statusBanner.classList.add("hidden");
  els.correctionBanner.classList.add("hidden");
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  let data = null;
  try {
    data = await res.json();
  } catch (_) {}
  if (!res.ok) {
    throw new Error((data && data.detail) || `Request failed (${res.status}).`);
  }
  return data;
}

/* ---------------- NAVIGATION (Homepage -> Explore -> Destinations) ---------------- */

function navigateTo(viewName, pushHash = true) {
  const allowed = new Set(["home", "explore", "recommend", "countries", "model"]);
  const target = allowed.has(viewName) ? viewName : "home";

  clearBanners();
  els.views.forEach((v) => v.classList.toggle("active", v.id === `view-${target}`));
  if (pushHash && window.location.hash !== `#${target}`) {
    window.location.hash = target;
  }
  window.scrollTo({ top: 0 });

  if (target !== "home" && target !== "explore" && !state.initialized) {
    initializeApp();
  }
  if (target === "model" && !state.modelLoaded) {
    loadModelInfo();
  }
}

async function initializeApp() {
  try {
    renderChips(els.moodOptions, MOODS, "mood");
    renderChips(els.themeOptions, THEMES, "theme");
    const [genres, countries] = await Promise.all([
      fetchJson(`${API_BASE}/api/genres`),
      fetchJson(`${API_BASE}/api/countries`),
    ]);
    state.genresList = genres;
    state.countriesList = countries;

    els.explorerGenre.innerHTML = `<option value="">All Genres</option>`;
    for (const g of genres) {
      const opt = document.createElement("option");
      opt.value = g.name;
      opt.textContent = g.name;
      els.explorerGenre.appendChild(opt);
    }

    els.countryFilter.innerHTML = `<option value="">Choose a country...</option>`;
    els.explorerCountrySelect.innerHTML = `<option value="">Choose a country...</option>`;
    for (const c of countries) {
      const opt1 = document.createElement("option");
      opt1.value = c.name;
      opt1.textContent = `${c.name} (${c.total})`;
      els.countryFilter.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = c.name;
      opt2.textContent = `${c.name} (${c.total})`;
      els.explorerCountrySelect.appendChild(opt2);
    }

    renderDynamicGenreSelects();
    state.initialized = true;
  } catch (_) {
    showBanner("Unable to connect to the recommendation service. Please ensure the backend server is running.");
  }
}

function renderChips(container, labels, groupName) {
  container.innerHTML = "";
  for (const label of labels) {
    const lbl = document.createElement("label");
    lbl.className = "chip-label";
    lbl.innerHTML = `<input type="checkbox" name="${groupName}" value="${escapeHtml(label)}" /> <span>${escapeHtml(label)}</span>`;
    container.appendChild(lbl);
  }
}

function renderDynamicGenreSelects() {
  const prevValues = Array.from(document.querySelectorAll(".pref-genre-select")).map((s) => s.value);
  const count = parseInt(els.genreCountSelect.value, 10) || 0;
  els.dynamicGenresContainer.innerHTML = "";
  for (let i = 1; i <= count; i++) {
    const wrap = document.createElement("div");
    wrap.className = "control-group";
    const optionsHtml = state.genresList
      .map((g) => `<option value="${escapeHtml(g.name)}">${escapeHtml(g.name)}</option>`)
      .join("");
    wrap.innerHTML = `
      <label for="pref-genre-${i}">Genre ${i}</label>
      <select id="pref-genre-${i}" class="pref-genre-select">
        <option value="">Select genre...</option>
        ${optionsHtml}
      </select>
    `;
    const sel = wrap.querySelector("select");
    if (prevValues[i - 1]) sel.value = prevValues[i - 1];
    els.dynamicGenresContainer.appendChild(wrap);
  }
}

/* ---------------- MODE SWITCHING (Title-Based vs Manual) ---------------- */

function switchMode(mode) {
  state.preferenceMode = mode;
  clearBanners();
  els.resultsSection.classList.add("hidden");

  const isTitle = mode === "title_based";
  els.modeTitleBtn.classList.toggle("active", isTitle);
  els.modeManualBtn.classList.toggle("active", !isTitle);
  els.modeTitlePanel.classList.toggle("hidden", !isTitle);
  els.modeManualPanel.classList.toggle("hidden", isTitle);

  updateSettingsVisibility();
}

function updateSettingsVisibility() {
  if (state.preferenceMode === "title_based") {
    els.settingsSection.classList.toggle("hidden", state.referenceTitles.length === 0);
  } else {
    els.settingsSection.classList.remove("hidden");
  }
}

/* ---------------- MULTI-TITLE REFERENCE MANAGEMENT ---------------- */

function renderSelectedChips() {
  const count = state.referenceTitles.length;
  els.refCountLabel.textContent = `${count} reference title${count === 1 ? "" : "s"} added (up to ${MAX_REFERENCE_TITLES})`;
  els.clearRefsBtn.classList.toggle("hidden", count === 0);
  els.selectedChips.innerHTML = "";

  for (const item of state.referenceTitles) {
    const chip = document.createElement("div");
    chip.className = "ref-chip";
    chip.innerHTML = `
      <span><strong>${escapeHtml(item.title)}</strong> <span class="ref-chip-meta">(${item.release_year} · ${escapeHtml(item.type)})</span></span>
      <button class="ref-chip-remove" type="button" aria-label="Remove ${escapeHtml(item.title)}">×</button>
    `;
    chip.querySelector("button").addEventListener("click", () => {
      removeReferenceTitle(item.show_id);
    });
    els.selectedChips.appendChild(chip);
  }
}

async function addReferenceTitle(record, correctionMsg = null) {
  if (state.referenceTitles.some((t) => t.show_id === record.show_id)) {
    showCorrection(`"${record.title}" is already in your reference list.`);
    els.searchInput.value = "";
    els.searchResults.classList.add("hidden");
    return;
  }
  if (state.referenceTitles.length >= MAX_REFERENCE_TITLES) {
    showBanner(`You can add up to ${MAX_REFERENCE_TITLES} reference titles.`);
    return;
  }

  state.referenceTitles.push(record);
  els.searchInput.value = "";
  els.searchResults.classList.add("hidden");
  els.disambiguationBox.classList.add("hidden");
  els.resultsSection.classList.add("hidden");
  clearBanners();
  if (correctionMsg) showCorrection(correctionMsg);

  renderSelectedChips();
  updateSettingsVisibility();
  await refreshTasteProfile();
}

async function removeReferenceTitle(showId) {
  state.referenceTitles = state.referenceTitles.filter((t) => t.show_id !== showId);
  els.resultsSection.classList.add("hidden");
  renderSelectedChips();
  updateSettingsVisibility();
  await refreshTasteProfile();
}

async function clearAllReferences() {
  state.referenceTitles = [];
  state.tasteProfile = null;
  els.tasteProfilePanel.classList.add("hidden");
  els.resultsSection.classList.add("hidden");
  renderSelectedChips();
  updateSettingsVisibility();
}

async function refreshTasteProfile() {
  if (state.referenceTitles.length === 0) {
    state.tasteProfile = null;
    els.tasteProfilePanel.classList.add("hidden");
    return;
  }
  try {
    const ids = state.referenceTitles.map((t) => t.show_id);
    const profile = await fetchJson(`${API_BASE}/api/taste-profile`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_title_ids: ids }),
    });
    state.tasteProfile = profile;
    renderTasteProfile(profile);
  } catch (err) {
    showBanner(err.message);
  }
}

function renderTasteProfile(profile) {
  const genres = (profile.top_genres || []).map((g) => `${g.name} (${g.count})`).join(", ") || "—";
  const moods = (profile.inferred_moods || []).join(", ") || "Mixed / Neutral";
  const countries = (profile.top_countries || []).map((c) => `${c.name} (${c.count})`).join(", ") || "—";
  const directors = (profile.top_directors || []).map((d) => d.name).join(", ") || "—";
  const types = Object.entries(profile.content_types || {})
    .map(([k, v]) => `${v} ${k}${v === 1 ? "" : "s"}`)
    .join(", ");

  els.tasteProfileContent.innerHTML = `
    <div class="profile-item"><strong>Top Genres</strong>${escapeHtml(genres)}</div>
    <div class="profile-item"><strong>Recurring Moods</strong>${escapeHtml(moods)}</div>
    <div class="profile-item"><strong>Common Countries</strong>${escapeHtml(countries)}</div>
    <div class="profile-item"><strong>Content Mix &amp; Directors</strong>${escapeHtml(types)}${directors !== "—" ? ` · ${escapeHtml(directors)}` : ""}</div>
  `;
  els.tasteProfilePanel.classList.remove("hidden");
}

function renderSearchDropdown(items) {
  els.searchResults.innerHTML = "";
  if (!items || items.length === 0) {
    els.searchResults.innerHTML = `<div class="search-result-item"><em>No matching titles found.</em></div>`;
    els.searchResults.classList.remove("hidden");
    return;
  }
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "search-result-item";
    row.innerHTML = `<span>${escapeHtml(item.title)}</span><span class="search-result-meta">${escapeHtml(item.type)} · ${item.release_year}</span>`;
    row.addEventListener("click", () => {
      // Adds title to reference list and updates taste profile — NEVER auto-recommends.
      addReferenceTitle(item);
    });
    els.searchResults.appendChild(row);
  }
  els.searchResults.classList.remove("hidden");
}

function renderDisambiguation(candidates) {
  els.disambiguationList.innerHTML = "";
  for (const c of candidates) {
    const row = document.createElement("div");
    row.className = "disambig-item";
    row.innerHTML = `<span><strong>${escapeHtml(c.title)}</strong> (${c.release_year})</span><span class="search-result-meta">${escapeHtml(c.type)}</span>`;
    row.addEventListener("click", async () => {
      try {
        const fullRecord = await fetchJson(`${API_BASE}/api/title/${encodeURIComponent(c.show_id)}`);
        await addReferenceTitle(fullRecord);
      } catch (err) {
        showBanner(err.message);
      }
    });
    els.disambiguationList.appendChild(row);
  }
  els.disambiguationBox.classList.remove("hidden");
}

async function handleAutocomplete() {
  const q = els.searchInput.value.trim();
  if (q.length < 2) {
    els.searchResults.classList.add("hidden");
    return;
  }
  try {
    const items = await fetchJson(`${API_BASE}/api/title/suggestions?q=${encodeURIComponent(q)}&limit=10`);
    renderSearchDropdown(items);
  } catch (_) {}
}

async function resolveInputTitleOnEnter() {
  const raw = els.searchInput.value.trim();
  if (!raw) return;
  clearBanners();
  els.searchResults.classList.add("hidden");
  try {
    const res = await fetchJson(`${API_BASE}/api/title/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: raw, max_candidates: 8 }),
    });
    if (res.status === "ambiguous") {
      showCorrection(res.message);
      renderDisambiguation(res.candidates);
      return;
    }
    if (res.status === "not_found" || !res.resolved) {
      showBanner(res.message || "No matching title found.");
      return;
    }
    const fullRecord = await fetchJson(`${API_BASE}/api/title/${encodeURIComponent(res.resolved.show_id)}`);
    const note = res.corrected
      ? `Added ${fullRecord.title} (${fullRecord.release_year}) — searched for "${raw}".`
      : null;
    await addReferenceTitle(fullRecord, note);
  } catch (err) {
    showBanner(err.message);
  }
}

/* ---------------- EXPLICIT RECOMMENDATION GENERATION ---------------- */

async function handleGenerateRecommendations() {
  if (state.isRecommending) return;

  const isTitleMode = state.preferenceMode === "title_based";
  if (isTitleMode && state.referenceTitles.length === 0) {
    showBanner("Please add at least one movie or TV show you enjoy.");
    return;
  }

  const preferredGenres = Array.from(document.querySelectorAll(".pref-genre-select"))
    .map((sel) => sel.value.trim())
    .filter(Boolean);
  const moods = Array.from(document.querySelectorAll('input[name="mood"]:checked')).map((el) => el.value);
  const themes = Array.from(document.querySelectorAll('input[name="theme"]:checked')).map((el) => el.value);
  const customTheme = els.customThemeInput.value.trim() || null;
  const language = els.prefLanguage.value || null;
  const mode = els.countryMode.value;
  const chosenCountry = mode === "selected_countries" && els.countryFilter.value ? [els.countryFilter.value] : null;

  if (
    !isTitleMode &&
    !preferredGenres.length &&
    !moods.length &&
    !themes.length &&
    !language &&
    !chosenCountry &&
    !els.typeFilter.value
  ) {
    showBanner("Please select at least one genre, mood, theme, language, country, or content type.");
    return;
  }

  clearBanners();
  state.isRecommending = true;
  els.recommendBtn.disabled = true;
  els.loadingIndicator.classList.remove("hidden");
  els.resultsSection.classList.add("hidden");

  const payload = {
    preference_mode: state.preferenceMode,
    reference_title_ids: isTitleMode ? state.referenceTitles.map((t) => t.show_id) : null,
    top_k: parseInt(els.topKSelect.value, 10) || 10,
    preferred_genres: !isTitleMode && preferredGenres.length ? preferredGenres : null,
    moods: !isTitleMode && moods.length ? moods : null,
    themes: !isTitleMode && themes.length ? themes : null,
    custom_theme: !isTitleMode ? customTheme : null,
    preferred_language: !isTitleMode ? language : null,
    country_mode: mode,
    countries: chosenCountry,
    content_type: els.typeFilter.value || null,
    release_year_min: els.yearMin.value ? parseInt(els.yearMin.value, 10) : null,
    release_year_max: els.yearMax.value ? parseInt(els.yearMax.value, 10) : null,
    min_similarity: parseFloat(els.minSimilarity.value) || 0.0001,
    ranking_strategy: els.rankingStrategy.value || "best_overall",
  };

  try {
    const data = await fetchJson(`${API_BASE}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderRecommendations(data);
  } catch (err) {
    showBanner(err.message);
  } finally {
    state.isRecommending = false;
    els.recommendBtn.disabled = false;
    els.loadingIndicator.classList.add("hidden");
  }
}

function buildChannelTable(ch) {
  const entries = Object.entries(ch || {});
  if (entries.length === 0) return "<p class='empty-message'>No channel breakdown available.</p>";
  const rows = entries
    .map(([k, v]) => `<tr><td>${escapeHtml(k.replace("_", " "))}</td><td>${(Number(v) * 100).toFixed(1)}%</td></tr>`)
    .join("");
  return `<table class="channel-table"><thead><tr><th>Feature Channel</th><th>Similarity</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function attachCardActions(card, detailBox, rec) {
  card.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.action;
      detailBox.classList.remove("hidden");

      if (action === "explain") {
        const tasteList = (rec.taste_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
        detailBox.innerHTML = `
          <p><strong>Why this was recommended:</strong></p>
          <p>${escapeHtml(rec.explanation)}</p>
          ${tasteList ? `<ul style="padding-left:18px; margin-top:6px;">${tasteList}</ul>` : ""}
          ${buildChannelTable(rec.channel_similarities)}
        `;
      } else if (action === "synopsis") {
        detailBox.innerHTML = rec.synopsis
          ? `<p><strong>Story:</strong> ${escapeHtml(rec.synopsis)}</p>`
          : `<em>Synopsis unavailable.</em>`;
      } else if (action === "metadata") {
        detailBox.textContent = "Loading cast and crew...";
        try {
          const meta = await fetchJson(`${API_BASE}/api/title/${encodeURIComponent(rec.show_id)}/metadata`);
          if (meta.verification_status === "unavailable") {
            detailBox.innerHTML = `<em>No verified external cast or crew details available. Director: ${escapeHtml(rec.director)}.</em>`;
          } else {
            detailBox.innerHTML = `
              <p><strong>Official Title:</strong> ${escapeHtml(meta.official_title || rec.title)}</p>
              <p><strong>Lead Actors:</strong> ${escapeHtml((meta.lead_actors || []).join(", ") || "Unavailable")}</p>
              <p><strong>Lead Actresses:</strong> ${escapeHtml((meta.lead_actresses || []).join(", ") || "Unavailable")}</p>
              <p><strong>Music Composer:</strong> ${escapeHtml((meta.music_composers || []).join(", ") || "Unavailable")}</p>
              <p><strong>Screenwriters:</strong> ${escapeHtml((meta.screenwriters || []).join(", ") || "Unavailable")}</p>
              <p class="extra-line">Source: ${escapeHtml(meta.source || "Verified source")}</p>
            `;
          }
        } catch (err) {
          detailBox.textContent = `Could not load cast and crew: ${err.message}`;
        }
      } else if (action === "awards") {
        detailBox.textContent = "Loading awards...";
        try {
          const aw = await fetchJson(`${API_BASE}/api/title/${encodeURIComponent(rec.show_id)}/awards`);
          if (!aw.has_verified_awards) {
            detailBox.innerHTML = `<em>No verified award information available.</em>`;
          } else {
            const items = [...aw.wins, ...aw.nominations]
              .slice(0, 10)
              .map((a) => `<li><strong>[${escapeHtml(a.outcome)}]</strong> ${escapeHtml(a.award)}${a.year ? ` (${a.year})` : ""}</li>`)
              .join("");
            detailBox.innerHTML = `<p>${escapeHtml(aw.message)}</p><ul>${items}</ul>`;
          }
        } catch (err) {
          detailBox.textContent = `Could not load awards: ${err.message}`;
        }
      }
    });
  });
}

function renderRecommendations(data) {
  els.resultsList.innerHTML = "";
  const refNote = data.preference_mode === "title_based"
    ? ` based on ${data.reference_count} reference title${data.reference_count === 1 ? "" : "s"}`
    : " based on your manual preferences";
  els.resultsSummary.textContent = `${data.returned_count} titles found${refNote}`;

  if (!data.recommendations || data.recommendations.length === 0) {
    els.resultsList.innerHTML = `<p class="empty-message">No titles matched your selected preferences and minimum similarity threshold. Try relaxing a filter.</p>`;
    els.resultsSection.classList.remove("hidden");
    return;
  }

  for (const rec of data.recommendations) {
    const card = document.createElement("article");
    card.className = "rec-card";
    const simPct = (rec.similarity_score * 100).toFixed(1);
    const tasteBadge = rec.taste_match_score !== null && rec.taste_match_score !== undefined
      ? `<span class="badge">Taste match: ${(rec.taste_match_score * 100).toFixed(0)}%</span>`
      : "";
    const ratingText = rec.audience_rating !== null && rec.audience_rating !== undefined
      ? `Rating: ${rec.audience_rating}/10 (${rec.rating_source || "External"})`
      : "Rating information unavailable.";
    const synopsisText = rec.synopsis || "Synopsis unavailable.";

    const detailBox = document.createElement("div");
    detailBox.className = "rec-details-panel hidden";

    card.innerHTML = `
      <div class="rec-card-top">
        <h3 class="rec-title">${escapeHtml(rec.title)} (${rec.release_year})</h3>
        <div class="score-badges">
          <span class="badge badge-dark">CRS similarity: ${simPct}%</span>
          ${tasteBadge}
        </div>
      </div>
      <p class="rec-meta">${escapeHtml(rec.type)} · ${escapeHtml(rec.country)} · ${escapeHtml(rec.rating)} · ${escapeHtml(rec.duration)}</p>
      <p class="rec-genres">Genres: ${escapeHtml(rec.listed_in)} · Director: ${escapeHtml(rec.director)} · ${escapeHtml(ratingText)}</p>
      <p class="rec-synopsis">${escapeHtml(synopsisText)}</p>
      <p class="rec-explanation">${escapeHtml(rec.explanation)}</p>
      <div class="rec-details-group">
        <button class="btn btn-secondary btn-small" data-action="explain" type="button">Why This Was Recommended</button>
        <button class="btn btn-secondary btn-small" data-action="synopsis" type="button">Expand Synopsis</button>
        <button class="btn btn-secondary btn-small" data-action="metadata" type="button">Show Cast &amp; Crew</button>
        <button class="btn btn-secondary btn-small" data-action="awards" type="button">Show Awards</button>
      </div>
    `;
    card.appendChild(detailBox);
    attachCardActions(card, detailBox, rec);
    els.resultsList.appendChild(card);
  }
  els.resultsSection.classList.remove("hidden");
  els.resultsSection.scrollIntoView({ behavior: "auto", block: "start" });
}

/* ---------------- COUNTRY EXPLORER ---------------- */

async function selectExplorerCountry(country) {
  state.explorer.country = country;
  state.explorer.page = 1;
  state.explorer.year = "";

  if (!country) {
    els.explorerStats.classList.add("hidden");
    els.explorerFilters.classList.add("hidden");
    els.explorerListSection.classList.add("hidden");
    return;
  }

  try {
    const stats = await fetchJson(`${API_BASE}/api/countries/stats?country=${encodeURIComponent(country)}`);
    els.explorerCountryHeading.textContent = stats.selected_country;
    els.statTotal.textContent = stats.total_titles;
    els.statMovies.textContent = stats.movies;
    els.statTv.textContent = stats.tv_shows;
    const topGenresText = (stats.top_genres || []).slice(0, 6).map((g) => g.name).join(", ");
    els.statGenres.textContent = topGenresText ? `Top genres: ${topGenresText}` : "";

    const years = (stats.release_year_distribution || []).map((x) => x.year).sort((a, b) => b - a);
    els.explorerYear.innerHTML = `<option value="">All Years</option>`;
    for (const y of years) {
      const opt = document.createElement("option");
      opt.value = String(y);
      opt.textContent = String(y);
      els.explorerYear.appendChild(opt);
    }

    els.explorerStats.classList.remove("hidden");
    els.explorerFilters.classList.remove("hidden");
    await loadExplorerTitles();
  } catch (err) {
    showBanner(`Could not load country data: ${err.message}`);
  }
}

async function loadExplorerTitles() {
  const ex = state.explorer;
  if (!ex.country) return;

  const params = new URLSearchParams({
    country: ex.country,
    page: String(ex.page),
    page_size: String(ex.pageSize),
    sort: ex.sort,
  });
  if (ex.type) params.set("type", ex.type);
  if (ex.genre) params.set("genre", ex.genre);
  if (ex.year) params.set("release_year", ex.year);
  if (ex.search) params.set("search", ex.search);

  els.explorerLoading.classList.remove("hidden");
  try {
    const data = await fetchJson(`${API_BASE}/api/countries/titles?${params.toString()}`);
    els.explorerCountSummary.textContent = `${data.total} titles · Page ${data.page} of ${data.total_pages}`;
    els.explorerTitleList.innerHTML = "";

    if (!data.items || data.items.length === 0) {
      els.explorerTitleList.innerHTML = `<p class="empty-message">No titles matched your filters for ${escapeHtml(ex.country)}.</p>`;
    } else {
      for (const item of data.items) {
        const card = document.createElement("article");
        card.className = "rec-card";
        const detailBox = document.createElement("div");
        detailBox.className = "rec-details-panel hidden";
        card.innerHTML = `
          <div class="rec-card-top">
            <h3 class="rec-title">${escapeHtml(item.title)} (${item.release_year})</h3>
            <span class="badge">${escapeHtml(item.type)}</span>
          </div>
          <p class="rec-meta">${escapeHtml(item.country)} · ${escapeHtml(item.rating)} · ${escapeHtml(item.duration)}</p>
          <p class="rec-genres">Genres: ${escapeHtml(item.listed_in)} · Director: ${escapeHtml(item.director)}</p>
          <div class="rec-details-group">
            <button class="btn btn-secondary btn-small" data-action="metadata" type="button">View Details</button>
            <button class="btn btn-secondary btn-small" data-action="awards" type="button">Awards</button>
            <button class="btn btn-primary btn-small" data-add-ref="${escapeHtml(item.show_id)}" type="button">Add to My Taste List</button>
          </div>
        `;
        card.appendChild(detailBox);
        attachCardActions(card, detailBox, item);
        card.querySelector("button[data-add-ref]").addEventListener("click", async () => {
          navigateTo("recommend");
          switchMode("title_based");
          await addReferenceTitle(item);
        });
        els.explorerTitleList.appendChild(card);
      }
    }

    renderExplorerPagination(data.page, data.total_pages);
    els.explorerListSection.classList.remove("hidden");
  } catch (err) {
    showBanner(`Could not load titles: ${err.message}`);
  } finally {
    els.explorerLoading.classList.add("hidden");
  }
}

function renderExplorerPagination(page, totalPages) {
  els.explorerPagination.innerHTML = "";
  if (totalPages <= 1) return;

  const prev = document.createElement("button");
  prev.className = "btn btn-secondary btn-small";
  prev.textContent = "Previous";
  prev.disabled = page <= 1;
  prev.addEventListener("click", () => {
    state.explorer.page = page - 1;
    loadExplorerTitles();
  });

  const info = document.createElement("span");
  info.textContent = `Page ${page} of ${totalPages}`;

  const next = document.createElement("button");
  next.className = "btn btn-secondary btn-small";
  next.textContent = "Next";
  next.disabled = page >= totalPages;
  next.addEventListener("click", () => {
    state.explorer.page = page + 1;
    loadExplorerTitles();
  });

  els.explorerPagination.append(prev, info, next);
}

/* ---------------- MODEL INFO ---------------- */

async function loadModelInfo() {
  try {
    const info = await fetchJson(`${API_BASE}/api/model/info`);
    const id = info.identity || {};
    const ds = info.dataset || {};
    const vec = info.vectorization || {};
    const sim = info.similarity || {};
    const meth = info.methodology || {};
    const ev = info.evaluation || {};
    const ext = info.external_metadata || {};

    const channelRows = (info.feature_channels || [])
      .map((c) => `<tr><td>${escapeHtml(c.name)}</td><td>${escapeHtml(c.purpose)}</td><td>${c.weight}</td><td>${c.dimensions}</td><td>${escapeHtml(c.status)}</td></tr>`)
      .join("");
    const expRows = (ev.experiments || [])
      .map((r) => `<tr><td>${escapeHtml(r.experiment)}</td><td>${r.precision_at_k ?? "—"}</td><td>${r.recall_at_k ?? "—"}</td><td>${r.f1_at_k ?? "—"}</td><td>${r.diversity ?? "—"}</td><td>${r.catalog_coverage ?? "—"}</td><td>${r.cross_type_rec_rate ?? "—"}</td><td>${r.eval_time_seconds ?? "—"}s</td></tr>`)
      .join("");
    const ablRows = (ev.ablation || [])
      .map((r) => `<tr><td>${escapeHtml(r.experiment)}</td><td>${r.num_features}</td><td>${r.precision_at_k}</td><td>${r.diversity}</td><td>${r.catalog_coverage}</td><td>${r.cross_type_rec_rate}</td></tr>`)
      .join("");
    const archNodes = (meth.pipeline_steps || [])
      .map((step, i, arr) => `<div class="arch-node">${escapeHtml(step)}</div>${i < arr.length - 1 ? '<div class="arch-arrow">↓</div>' : ""}`)
      .join("");
    const providerRows = (ext.providers || [])
      .map((p) => `<tr><td>${escapeHtml(p.name)}</td><td>${escapeHtml(p.status)}</td></tr>`)
      .join("");
    const missingBefore = Object.entries(ds.missing_values_before || {})
      .filter(([, v]) => v > 0)
      .map(([k, v]) => `${k}: ${v}`)
      .join(", ") || "None";

    els.modelInfoOutput.innerHTML = `
      <div class="model-section">
        <h3>1. Model Identity</h3>
        <table class="data-table"><tbody>
          <tr><th>Project</th><td>${escapeHtml(id.project_name)}</td></tr>
          <tr><th>Model Name</th><td>${escapeHtml(id.model_name)}</td></tr>
          <tr><th>Paradigm</th><td>${escapeHtml(id.paradigm)} (Session-based multi-reference &amp; manual profiling)</td></tr>
          <tr><th>Algorithm</th><td>${escapeHtml(id.algorithm)}</td></tr>
          <tr><th>Vectorization</th><td>${escapeHtml(id.vectorization)}</td></tr>
          <tr><th>Similarity Metric</th><td>${escapeHtml(id.similarity_metric)}</td></tr>
          <tr><th>Artifact Status</th><td>${escapeHtml(id.artifact_status)}</td></tr>
          <tr><th>Dataset Source</th><td>${escapeHtml(id.dataset_source)}</td></tr>
        </tbody></table>
      </div>
      <div class="model-section">
        <h3>2. Architecture Pipeline</h3>
        <div class="arch-flow">${archNodes}</div>
      </div>
      <div class="model-section">
        <h3>3. Dataset Information</h3>
        <table class="data-table"><tbody>
          <tr><th>Original Records</th><td>${ds.original_record_count ?? "—"}</td></tr>
          <tr><th>Processed Records</th><td>${ds.processed_record_count ?? "—"}</td></tr>
          <tr><th>Duplicates Removed</th><td>${ds.duplicates_removed ?? "—"}</td></tr>
          <tr><th>Movies / TV Shows</th><td>${ds.movies_count} / ${ds.tv_shows_count}</td></tr>
          <tr><th>Unique Countries</th><td>${ds.unique_countries}</td></tr>
          <tr><th>Unique Genres / Categories</th><td>${ds.unique_genres}</td></tr>
          <tr><th>Unique Valid Directors</th><td>${ds.unique_directors}</td></tr>
          <tr><th>Feature Dimensions</th><td>${ds.total_feature_dimensions}</td></tr>
          <tr><th>Columns Used</th><td>${escapeHtml((ds.columns_used || []).join(", "))}</td></tr>
          <tr><th>Columns Absent from Raw CSV</th><td>${escapeHtml((ds.columns_not_in_dataset || []).join(", "))}</td></tr>
          <tr><th>Missing / Placeholder Values (Before)</th><td>${escapeHtml(missingBefore)}</td></tr>
        </tbody></table>
      </div>
      <div class="model-section">
        <h3>4. Preprocessing Operations</h3>
        <ul>${(info.preprocessing || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
      </div>
      <div class="model-section">
        <h3>5. Feature Engineering Channels</h3>
        <div class="table-scroll"><table class="data-table">
          <thead><tr><th>Feature</th><th>Purpose</th><th>Weight</th><th>Dimensions</th><th>Status</th></tr></thead>
          <tbody>${channelRows}</tbody>
        </table></div>
      </div>
      <div class="model-section">
        <h3>6. Vectorization Configuration</h3>
        <table class="data-table"><tbody>
          <tr><th>Vectorizer</th><td>${escapeHtml(vec.vectorizer_type)}</td></tr>
          <tr><th>N-gram Range</th><td>${escapeHtml(JSON.stringify(vec.channel_ngram_range))}</td></tr>
          <tr><th>Min DF</th><td>${vec.channel_min_df}</td></tr>
          <tr><th>Max DF (High / Low Cardinality)</th><td>${vec.channel_max_df_high_cardinality} / ${vec.channel_max_df_low_cardinality}</td></tr>
          <tr><th>Stop Words</th><td>${escapeHtml(vec.channel_stop_words)}</td></tr>
          <tr><th>Sublinear TF Scaling</th><td>${vec.tfidf_sublinear_tf ? "Enabled" : "Disabled"}</td></tr>
          <tr><th>Matrix Format</th><td>${escapeHtml(vec.sparse_matrix_format)}</td></tr>
          <tr><th>Total Sparse Features</th><td>${vec.total_features}</td></tr>
        </tbody></table>
      </div>
      <div class="model-section">
        <h3>7. Similarity &amp; Multi-Title Aggregation</h3>
        <p>${escapeHtml(sim.interpretation)}</p>
        <ul>
          <li><strong>Multi-Title Aggregation:</strong> Equal-weighted (or user-weighted) average of L2-normalized reference title vectors, re-normalized for cosine similarity.</li>
          <li><strong>Exclusion Rule:</strong> All supplied reference titles are strictly excluded from recommendations.</li>
          <li><strong>Minimum Threshold:</strong> ${sim.min_similarity_threshold} (zero-similarity excluded)</li>
          <li><strong>Tie-Breaking:</strong> ${escapeHtml(sim.tie_breaking)}</li>
          <li><strong>Title Matching:</strong> ${escapeHtml(meth.title_matching)}</li>
        </ul>
      </div>
      <div class="model-section">
        <h3>8. Evaluation &amp; Experiments</h3>
        <div class="note-box">${escapeHtml(ev.disclaimer)}</div>
        <div class="table-scroll"><table class="data-table">
          <thead><tr><th>Experiment</th><th>P@10</th><th>R@10</th><th>F1@10</th><th>Diversity</th><th>Coverage</th><th>Cross-Type</th><th>Time</th></tr></thead>
          <tbody>${expRows || "<tr><td colspan='8'>No evaluation report available.</td></tr>"}</tbody>
        </table></div>
        ${ablRows ? `<div class="table-scroll"><table class="data-table">
          <thead><tr><th>Ablation</th><th>Features</th><th>P@10</th><th>Diversity</th><th>Coverage</th><th>Cross-Type</th></tr></thead>
          <tbody>${ablRows}</tbody>
        </table></div>` : ""}
      </div>
      <div class="model-section">
        <h3>9. External Metadata &amp; Awards Providers</h3>
        <table class="data-table">
          <thead><tr><th>Provider</th><th>Status</th></tr></thead>
          <tbody>${providerRows}</tbody>
        </table>
        <p><strong>Cached Metadata Records:</strong> ${ext.cached_metadata_count ?? 0} · <strong>Cached Awards Records:</strong> ${ext.cached_awards_count ?? 0}</p>
        <p class="extra-line">${escapeHtml(ext.matching_policy)} ${escapeHtml(ext.awards_policy)}</p>
      </div>
      <div class="model-section">
        <h3>10. Limitations</h3>
        <ul>${(info.limitations || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
      </div>
    `;
    state.modelLoaded = true;
  } catch (err) {
    els.modelInfoOutput.innerHTML = `<p class="empty-message">Could not load model information: ${escapeHtml(err.message)}</p>`;
  }
}

/* ---------------- EVENT BINDINGS ---------------- */

els.exploreBtn.addEventListener("click", () => navigateTo("explore"));
els.backHomeBtn.addEventListener("click", () => navigateTo("home"));

document.querySelectorAll("[data-nav]").forEach((el) => {
  el.addEventListener("click", () => navigateTo(el.dataset.nav));
});

window.addEventListener("hashchange", () => {
  const hash = (window.location.hash || "#home").replace("#", "");
  navigateTo(hash, false);
});

els.modeTitleBtn.addEventListener("click", () => switchMode("title_based"));
els.modeManualBtn.addEventListener("click", () => switchMode("manual"));
els.clearRefsBtn.addEventListener("click", clearAllReferences);

els.searchInput.addEventListener("input", () => {
  clearTimeout(state.searchDebounceTimer);
  state.searchDebounceTimer = setTimeout(handleAutocomplete, 220);
});
els.searchInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    resolveInputTitleOnEnter();
  }
});

els.genreCountSelect.addEventListener("change", renderDynamicGenreSelects);
els.countryMode.addEventListener("change", () => {
  els.specificCountryWrap.classList.toggle("hidden", els.countryMode.value !== "selected_countries");
});
els.recommendBtn.addEventListener("click", handleGenerateRecommendations);

// Country Explorer events
els.explorerCountrySelect.addEventListener("change", () => selectExplorerCountry(els.explorerCountrySelect.value));
els.typeToggleBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.typeToggleBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.explorer.type = btn.dataset.type;
    state.explorer.page = 1;
    loadExplorerTitles();
  });
});
els.explorerGenre.addEventListener("change", () => {
  state.explorer.genre = els.explorerGenre.value;
  state.explorer.page = 1;
  loadExplorerTitles();
});
els.explorerYear.addEventListener("change", () => {
  state.explorer.year = els.explorerYear.value;
  state.explorer.page = 1;
  loadExplorerTitles();
});
els.explorerSort.addEventListener("change", () => {
  state.explorer.sort = els.explorerSort.value;
  state.explorer.page = 1;
  loadExplorerTitles();
});
els.explorerSearch.addEventListener("input", () => {
  clearTimeout(state.explorerSearchTimer);
  state.explorerSearchTimer = setTimeout(() => {
    state.explorer.search = els.explorerSearch.value.trim();
    state.explorer.page = 1;
    loadExplorerTitles();
  }, 250);
});

document.addEventListener("click", (e) => {
  if (!e.target.closest(".search-block")) {
    els.searchResults.classList.add("hidden");
  }
});

// Respect initial URL hash on direct section load
const initialHash = (window.location.hash || "#home").replace("#", "");
if (initialHash && initialHash !== "home") {
  navigateTo(initialHash, false);
}

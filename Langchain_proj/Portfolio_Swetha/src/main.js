import data from "./data/portfolio-data.js";
import "./styles.css";

const byId = (id) => document.getElementById(id);
const mailLink = `mailto:${data.profile.email}`;
const phoneLink = `tel:${data.profile.phone.replace(/\s/g, "")}`;

function safeText(value) {
  return String(value ?? "");
}

function createLink({ href, text, className = "", target = "_blank" }) {
  const link = document.createElement("a");
  link.href = href;
  link.textContent = text;
  link.className = className;
  if (target) {
    link.target = target;
    link.rel = "noreferrer";
  }
  return link;
}

function renderHero() {
  byId("hero-name").textContent = data.profile.name;
  byId("hero-title").textContent = data.profile.headline;
  byId("hero-summary").textContent = data.profile.summary;

  const photo = byId("profile-photo");
  photo.src = data.profile.avatar;
  photo.addEventListener("error", () => {
    photo.style.display = "none";
  });

  const actions = byId("hero-actions");
  actions.append(
    createLink({ href: "#projects", text: "View Projects", className: "button button-primary", target: "" }),
    createLink({ href: data.profile.resume, text: "Download Resume", className: "button button-secondary" }),
    createLink({ href: data.profile.github, text: "GitHub", className: "button button-ghost" })
  );

  const stats = byId("hero-stats");
  data.metrics.forEach((metric) => {
    const item = document.createElement("div");
    item.className = "stat-item";
    item.innerHTML = `<dt>${safeText(metric.value)}</dt><dd>${safeText(metric.label)}</dd>`;
    stats.appendChild(item);
  });

  const focusList = byId("focus-list");
  data.focusAreas.forEach((area) => {
    const chip = document.createElement("span");
    chip.textContent = area;
    focusList.appendChild(chip);
  });
}

function renderHighlights() {
  const grid = byId("highlight-grid");
  data.highlights.forEach((highlight) => {
    const item = document.createElement("article");
    item.className = "highlight-card";
    item.innerHTML = `
      <h3>${safeText(highlight.title)}</h3>
      <p>${safeText(highlight.text)}</p>
    `;
    grid.appendChild(item);
  });
}

function renderProjects() {
  const grid = byId("project-grid");
  data.projects.forEach((project) => {
    const card = document.createElement("article");
    card.className = project.featured ? "project-card project-card-featured" : "project-card";

    const tech = project.tech.map((item) => `<span>${safeText(item)}</span>`).join("");
    const repoLink = project.repo
      ? `<a class="project-link" href="${project.repo}" target="_blank" rel="noreferrer">Repository</a>`
      : "";

    card.innerHTML = `
      <div class="project-meta">
        <span>${safeText(project.category)}</span>
        <span>${safeText(project.date)}</span>
      </div>
      <h3>${safeText(project.title)}</h3>
      <p>${safeText(project.description)}</p>
      <div class="tag-row">${tech}</div>
      ${repoLink}
    `;
    grid.appendChild(card);
  });
}

function renderSkills() {
  const groups = byId("skill-groups");
  data.skills.forEach((skillGroup) => {
    const group = document.createElement("article");
    group.className = "skill-card";
    group.innerHTML = `
      <h3>${safeText(skillGroup.group)}</h3>
      <div class="tag-row">${skillGroup.items.map((item) => `<span>${safeText(item)}</span>`).join("")}</div>
    `;
    groups.appendChild(group);
  });
}

function renderEducation() {
  const list = byId("education-list");
  data.education.forEach((item) => {
    const row = document.createElement("article");
    row.className = "timeline-item";
    row.innerHTML = `
      <div class="timeline-marker"></div>
      <div>
        <p class="timeline-period">${safeText(item.period)}</p>
        <h3>${safeText(item.name)}</h3>
        <p>${safeText(item.detail)}</p>
        <strong>${safeText(item.score)}</strong>
      </div>
    `;
    list.appendChild(row);
  });
}

function renderCodingProfiles() {
  const grid = byId("coding-profiles");
  data.codingProfiles.forEach((profile) => {
    const card = document.createElement("article");
    card.className = "coding-card";
    card.innerHTML = `
      <h3>${safeText(profile.name)}</h3>
      <p class="coding-stat">${safeText(profile.stat)}</p>
      <p>${safeText(profile.detail)}</p>
    `;
    grid.appendChild(card);
  });
}

function renderCertifications() {
  const list = byId("cert-list");
  data.certifications.forEach((certification) => {
    const row = document.createElement("article");
    row.className = "cert-item";
    row.innerHTML = `
      <div>
        <h3>${safeText(certification.name)}</h3>
        <p>${safeText(certification.issuer)}</p>
      </div>
      <span>${safeText(certification.date)}</span>
    `;
    list.appendChild(row);
  });
}

function renderContact() {
  byId("contact-copy").textContent =
    "Reach out for internships, project collaborations, peer learning, or student tech opportunities.";

  const actions = byId("contact-actions");
  actions.append(
    createLink({ href: mailLink, text: "Email", className: "button button-primary", target: "" }),
    createLink({ href: data.profile.linkedin, text: "LinkedIn", className: "button button-secondary" }),
    createLink({ href: data.profile.github, text: "GitHub", className: "button button-ghost" }),
    createLink({ href: phoneLink, text: "Call", className: "button button-ghost", target: "" })
  );

  byId("footer-copy").textContent = `${new Date().getFullYear()} ${data.profile.name}. Built for easy updates.`;
}

function setupNavigation() {
  const header = document.querySelector("[data-header]");
  const toggle = document.querySelector(".menu-toggle");
  const nav = document.querySelector(".site-nav");

  window.addEventListener("scroll", () => {
    header.classList.toggle("is-scrolled", window.scrollY > 8);
  });

  toggle.addEventListener("click", () => {
    const expanded = toggle.getAttribute("aria-expanded") === "true";
    toggle.setAttribute("aria-expanded", String(!expanded));
    nav.classList.toggle("is-open", !expanded);
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      toggle.setAttribute("aria-expanded", "false");
      nav.classList.remove("is-open");
    });
  });
}

renderHero();
renderHighlights();
renderProjects();
renderSkills();
renderEducation();
renderCodingProfiles();
renderCertifications();
renderContact();
setupNavigation();

"""Responsive cover and navigation for the oil palm study."""
import streamlit as st

STEPS = ("Home", "Problem", "Data", "Models", "Diagnosis", "Insights", "Recommendation")
PHOTO = "Try a photo"

# The masthead and cover share a single, isolated Streamlit component. The study
# itself still uses native Streamlit widgets, and each browser owns its state.
ARROW = """<svg viewBox="0 0 24 24" aria-hidden="true" width="22" height="22">
<path d="M3 12h17m-7-7 7 7-7 7" fill="none" stroke="currentColor" stroke-width="1.8"
stroke-linecap="round" stroke-linejoin="round"/></svg>"""

HTML = """
<header>
  <button class="brand" data-page="Home" aria-label="Sunway Oil Palmers home">
    <svg width="49" height="50" viewBox="0 0 60 60" fill="currentColor" aria-hidden="true">
      <path d="M29 24Q14 9 2 25Q16 19 29 27M31 24Q46 9 58 25Q44 19 31 27"/>
      <path d="M28 24Q22 5 5 12Q17 13 28 24M32 24Q38 5 55 12Q43 13 32 24"/>
      <path d="M30 25Q18 11 30 1Q42 11 30 25M26 27Q7 21 5 42Q14 29 26 27M34 27Q53 21 55 42Q46 29 34 27"/>
      <path d="M28 42Q29 51 23 57H35Q32 50 32 42Z"/>
      <g fill="#cb5d27">
        <ellipse cx="30" cy="32.7" rx="4" ry="5.2"/>
        <ellipse cx="21.3" cy="36.8" rx="3.7" ry="5.4" transform="rotate(28 21.3 36.8)"/>
        <ellipse cx="38.7" cy="36.8" rx="3.7" ry="5.4" transform="rotate(-28 38.7 36.8)"/>
        <circle cx="30" cy="42.5" r="3.5"/>
      </g>
    </svg>
    <span>Sunway<br>Oil Palmers</span>
  </button>
  <nav aria-label="Study pages" id="pages"></nav>
  <button class="photo" data-page="Try a photo">
    <svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" stroke="currentColor"
        fill="none" stroke-width="1.8" stroke-linejoin="round">
      <path d="M4 6.5h3L9 4h6l2 2.5h3a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8.5a2 2 0 0 1 2-2z"/>
      <circle cx="12" cy="13" r="4"/>
    </svg>Try a photo
  </button>
  <button class="menu" aria-label="Menu" aria-expanded="false" aria-controls="pages">
    <svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
      <path d="M2 5h20M2 12h20M2 19h20"/>
    </svg>
  </button>
</header>
<div id="cover" hidden>
  <section class="hero" aria-labelledby="question">
    <div class="intro">
      <div class="eyebrow">Oil palm ripeness study</div>
      <h1 id="question">Is this bunch<br><em>ready to harvest?</em></h1>
      <p>We trained a neural network to tell unripe, ripe and overripe oil palm fruit apart from a single photo. See how it could help field teams time the harvest.</p>
      <button class="start" data-page="Problem">Explore the study """ + ARROW + """</button>
    </div>
  </section>
  <section class="guide" aria-labelledby="grades">
    <div class="section-title">
      <h2 id="grades">Three stages of ripeness</h2>
      <button class="more" data-page="Data">Explore the data """ + ARROW + """</button>
    </div>
    <div class="grid">
      <figure>
        <img loading="lazy" src="app/static/63.webp" alt="A dark, tightly packed fruit bunch growing between palm fronds">
        <figcaption><h3>Unripe</h3>Calling this bunch ripe could lead to an early cut.</figcaption>
      </figure>
      <figure>
        <img loading="lazy" src="app/static/510.webp" alt="A ripe bunch with orange and red fruitlets among green ground cover">
        <figcaption><h3>Ripe</h3>Missing a ripe bunch could delay the harvest.</figcaption>
      </figure>
      <figure>
        <img loading="lazy" src="app/static/1171.webp" alt="An overripe bunch with gaps between the remaining red fruitlets">
        <figcaption><h3>Overripe</h3>A grader may need to inspect this bunch promptly.</figcaption>
      </figure>
    </div>
    <footer>Sunway Oil Palmers &nbsp; · &nbsp; Group 6
      <span>Grade examples from <a href="https://www.kaggle.com/datasets/ramadanizikri112/ripeness-of-oil-palm-fruit" target="_blank" rel="noopener">Kaggle</a> &nbsp;</span>
    </footer>
  </section>
</div>
"""

CSS = """
:host {display:block}
* {box-sizing:border-box}
[hidden] {display:none !important}
header, #cover {
  --ink:#123f32; --cream:#fbfaf5; --serif:var(--st-heading-font, Georgia, serif);
  font-family:var(--st-font, sans-serif); color:var(--ink);
}
button {
  display:inline-flex; align-items:center; justify-content:center; gap:10px;
  color:inherit; background:none; border:0; padding:0; font:inherit; cursor:pointer;
  transition:background .18s,color .18s; min-height:44px;
}
button:focus-visible, a:focus-visible {outline:3px solid #c55c1d; outline-offset:4px}
header,.guide {width:min(100%,1240px); margin-inline:auto}
header {display:flex; align-items:center; justify-content:space-between; gap:1.5rem;
        min-height:98px; padding:14px 0}
header.inner {border-bottom:1px solid #ced9cf}
.brand {flex-shrink:0; gap:10px; text-align:left; font:700 24px/.99 var(--serif); letter-spacing:-.8px}
nav {display:flex; align-items:center; justify-content:center; gap:clamp(15px,1.85vw,33px)}
nav button,.photo,.more,.start {font-weight:600; font-size:15px; white-space:nowrap}
nav button {position:relative}
nav button::after {content:""; position:absolute; height:2px; left:0; right:0; bottom:2px;
                     background:#217c57; transform:scaleX(0); transition:transform .18s}
nav button[aria-current],nav button:hover,.more:hover {color:#087350}
nav button[aria-current]::after,nav button:hover::after {transform:scaleX(1)}
.photo,.start {border-radius:40px}
.photo {color:white; background:var(--ink); padding:0 22px; min-height:46px}
.photo:hover {background:#006753}
.menu {display:none}
.hero {
  position:relative; display:flex; align-items:center; color:var(--cream); overflow:hidden;
  min-height:clamp(515px,43vw,740px); padding:clamp(52px,6vw,110px) 0;
  background:linear-gradient(90deg,rgba(5,31,22,.74),rgba(4,28,18,.47) 38%,transparent 67%),
             #09271a url("app/static/harvest.webp") 62% center/cover no-repeat;
}
.intro {width:min(86%,1200px); margin:auto}
.eyebrow {display:flex; align-items:center; gap:14px; font-size:12px; color:#ffe3a2;
          letter-spacing:.19em; font-weight:650; text-transform:uppercase}
.eyebrow::before {content:""; width:42px; height:2px; background:currentColor}
h1,h2,h3 {font-family:var(--serif); font-weight:600; margin:0; letter-spacing:-.035em}
h1 {font-size:clamp(56px,5.4vw,96px); line-height:1.04; margin:22px 0}
h1 em {font-weight:500; color:#ffe5a5}
p {font-size:clamp(17px,1.25vw,21px); line-height:1.6; max-width:min(47%,510px); margin:0}
.start {margin-top:32px; color:var(--ink); background:var(--cream); padding:0 26px; min-height:54px; gap:24px}
.start:hover {background:#ffe5a5}
.start svg,.more svg {transition:transform .18s}
.start:hover svg,.more:hover svg {transform:translateX(4px)}
.guide {padding-top:clamp(40px,4.5vw,76px)}
.section-title,footer {display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap}
h2 {font-size:clamp(33px,3vw,50px); line-height:1.13}
.more {gap:12px}
.grid {display:grid; grid-template-columns:repeat(3,1fr); gap:clamp(16px,2vw,32px); margin-top:28px}
figure {margin:0}
figure img {width:100%; aspect-ratio:1.55; object-fit:cover; border-radius:12px; display:block}
figcaption {color:#466259; line-height:1.5}
h3 {color:var(--ink); font-size:28px; margin:12px 0 3px}
footer {margin-top:52px; border-top:1px solid #ced9cf; padding-top:22px; color:#526c60; font-size:14px}
a {color:inherit}
@media(max-width:1190px) {
  header {flex-wrap:wrap; gap:10px; min-height:80px}
  .photo {margin-left:auto}
  .menu {display:inline-flex; width:44px}
  nav {order:4; display:none; width:100%; justify-content:flex-start; flex-wrap:wrap; gap:0 23px; padding-bottom:8px}
  nav.open {display:flex}
  .intro {width:89%}
  p {max-width:53%}
  .hero {background-position:58% center}
}
@media(max-width:860px) {
  .hero {background-image:linear-gradient(90deg,rgba(4,29,17,.9),rgba(4,29,17,.64) 50%,rgba(4,29,17,.12)),url("app/static/harvest.webp")}
  p {max-width:65%}
  h1 {font-size:clamp(46px,6.4vw,58px)}
  .grid {gap:16px}
}
@media(max-width:660px) {
  .brand {font-size:19px; gap:6px}
  .brand svg {width:36px; height:40px}
  .photo {font-size:13px; gap:6px; padding:0 13px; min-height:40px}
  .photo svg {width:17px}
  .menu {width:34px}
  header {gap:4px; padding:10px 0; min-height:70px}
  nav.open {display:grid; grid-template-columns:1fr 1fr; padding-top:8px}
  nav button {justify-self:start}
  .hero {min-height:590px; align-items:flex-end; padding:225px 0 36px;
         background-image:linear-gradient(0deg,#082b1f 0%,#082b1ff7 40%,rgba(7,36,25,.79) 56%,transparent 84%),url("app/static/harvest.webp");
         background-position:center,80% top; background-size:cover,auto 63%}
  .intro {width:88%}
  .eyebrow {font-size:10px; letter-spacing:.14em; gap:10px}
  .eyebrow::before {width:24px}
  h1 {font-size:clamp(36px,10vw,55px); margin:16px 0}
  p {font-size:16px; max-width:100%}
  .start {min-height:48px; margin-top:23px; padding:0 21px}
  .grid {grid-template-columns:1fr; margin-top:14px; gap:30px}
  .section-title {gap:0}
  h3 {margin-top:8px}
  footer {font-size:12px}
}
@media(max-width:370px) {
  .brand svg {display:none}
  h1 {font-size:32px}
}
@media(prefers-reduced-motion:reduce) {* {transition:none !important}}
"""

JS = """
export default function({parentElement: root, data, setTriggerValue}) {
  const nav = root.querySelector("nav")
  const menu = root.querySelector(".menu")
  if (!nav.childElementCount) {
    for (const page of data.pages) {
      const button = document.createElement("button")
      button.textContent = page
      button.dataset.page = page
      nav.append(button)
    }
  }
  function toggle(open) {
    nav.classList.toggle("open", open)
    menu.setAttribute("aria-expanded", String(open))
  }
  menu.onclick = () => {
    toggle(!nav.classList.contains("open"))
    if (nav.classList.contains("open")) nav.firstElementChild.focus()
  }
  root.querySelector("header").onkeydown = e => {
    if (e.key === "Escape" && nav.classList.contains("open")) {
      toggle(false)
      menu.focus()
    }
  }
  root.querySelector("header").classList.toggle("inner", data.current !== "Home")
  root.querySelector("#cover").hidden = data.current !== "Home"
  for (const button of root.querySelectorAll("[data-page]")) {
    const page = button.dataset.page
    if (page === data.current) button.setAttribute("aria-current", "page")
    else button.removeAttribute("aria-current")
    button.onclick = () => {
      toggle(false)
      root.querySelector("header").scrollIntoView({block:"start"})
      if (page !== data.current) setTriggerValue("navigate", page)
    }
  }
}
"""

_front = st.components.v2.component("palm_cover", html=HTML, css=CSS, js=JS)


def navigate():
    target = st.session_state.cover.navigate
    if target in (*STEPS, PHOTO):
        st.session_state.story = target


def front_page():
    st.session_state.setdefault("story", "Home")
    current = st.session_state.story
    _front(key="cover", data={"current": current, "pages": STEPS}, on_navigate_change=navigate)
    return current

// Page of one player: it draws what the server sends and sends back the clicks. It knows no rule.

// Same order as SUIT_NAMES and RANK_NAMES in cards.py; a test compares them.
const SUITS = ["denari", "coppe", "spade", "bastoni"];
const RANKS = ["4", "5", "6", "7", "Fante", "Cavallo", "Re", "Asso", "2", "3"];
// Seats are relative to this player, in play order: 1 plays next, 2 is the partner.
const PLAYERS = ["You", "Right", "Partner", "Left"];
const OCCUPANTS = { ai: "AI", here: "person", away: "not connected", free: "free seat" };

const byId = (id) => document.getElementById(id);
const cardName = (card) => `${RANKS[card % 10]} di ${SUITS[Math.floor(card / 10)]}`;
const isPresent = (occupant) => occupant === "ai" || occupant === "here";

let socket;
let isHost = false;
let choosing = false;  // Whether this page is still without a seat.
let changingSeats = false;  // Whether the host has opened the seats in the middle of a match.
const TRICK_TIME = 2800;  // Milliseconds a finished trick stays on the table.
let collected = null;  // Move at which the last trick was taken away.
let collecting;  // Timer that takes it away.
let last = null;  // Last message drawn, to draw it again when changingSeats changes.
// Code of the table, from the address; empty until the first visitor gets a new table.
let code = (new URLSearchParams(location.search).get("room") ?? "").toUpperCase();

function element(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function image(name, className, alt) {
  const node = element("img", className);
  node.src = `/static/cards/${name}.webp`;
  node.alt = alt;
  return node;
}

function button(content, onclick, className = "", enabled = true) {
  const node = element("button", className, content);
  node.onclick = onclick;
  node.disabled = !enabled;
  return node;
}

const send = (action) => socket.send(JSON.stringify(action));

function showPanel(children, className = "") {
  byId("panel").hidden = children.length === 0;
  byId("panel").className = className;
  byId("panel").replaceChildren(...children);
}

function showStatus(text, myTurn = false) {
  byId("status").textContent = text;
  byId("status").className = myTurn ? "my-turn" : "";
}

function statusText(view, seats) {
  const missing = PLAYERS.filter((_, seat) => !isPresent(seats[seat]));
  if (view === null) {
    if (missing.length) return `Waiting for: ${missing.join(", ")}`;
    return isHost ? "Everyone is here" : "Waiting for the host to start";
  }
  if (view.turn === null) return "";
  if (view.turn === 0) return view.trump === null ? "Choose trump" : "Your turn";
  return missing.length ? `Not connected: ${missing.join(", ")}` : `Waiting for: ${PLAYERS[view.turn]}`;
}

function showPlayers(view, seats) {
  for (const seat of [1, 2, 3]) {
    const player = byId(`player${seat}`);
    player.classList.toggle("turn", view !== null && view.turn === seat);
    player.classList.toggle("missing", !isPresent(seats[seat]));
    const plate = element("div", "plate", `${PLAYERS[seat]} · ${OCCUPANTS[seats[seat]]}`);
    player.replaceChildren(plate);
    if (isHost && (view === null || changingSeats)) {
      // The host has absolute seat 0, so its relative seats are also the absolute ones.
      const person = seats[seat] === "ai";
      player.append(button(person ? "Invite a person" : "Give to the AI",
        () => send({ type: "seat", seat, person }), "small"));
    } else {
      const backs = element("div", "backs");
      for (let i = 0; i < (view?.cards_left[seat] ?? 0); i++) backs.append(image("back", "", ""));
      player.append(backs);
    }
  }
  byId("seats-button").hidden = !isHost || view === null;
  byId("seats-button").textContent = changingSeats ? "Done" : "Seats";
}

const isTrickOver = (view) => view !== null && view.trick.length === 0 && view.last_trick !== null
  && collected !== view.move;

function showTrick(view) {
  // Between two tricks, keep the last one for a while; who won it is the next to play.
  const finished = isTrickOver(view);
  const [leader, cards] = view === null ? [0, []]
    : finished ? view.last_trick : [view.leader, view.trick];
  byId("trick").classList.toggle("old", finished);
  PLAYERS.forEach((_, seat) => {
    const card = cards[(seat - leader + 4) % 4];
    const slot = byId(`slot${seat}`);
    slot.classList.toggle("winner", finished && view.turn === seat);
    slot.replaceChildren(...(card === undefined ? [] : [image(card, "card", cardName(card))]));
  });
}

function showBar(view) {
  byId("trump").replaceChildren();
  byId("score").textContent = view === null ? "" : `You ${view.score[0]} – ${view.score[1]} Opponents`;
  if (view === null || view.trump === null) return;
  const suit = SUITS[view.trump];
  const chooser = `${PLAYERS[view.chooser]}${view.cricca ? ", with cricca" : ""}`;
  byId("trump").append(image(`suit-${suit}`, "suit", ""), `Trump: ${suit} (${chooser})`);
}

function showHand(view) {
  const cards = (view?.hand ?? []).map((card) => {
    const node = button(image(card, "card", cardName(card)),
      () => send({ move: view.move, type: "card", card }), "", view.legal_cards.includes(card));
    node.dataset.card = card;
    return node;
  });
  byId("hand").replaceChildren(...cards);
  byId("hand").classList.toggle("choosing", view?.turn === 0);
  byId("hand").classList.toggle("playing", cards.some((card) => !card.disabled));
}

// The link to send to friends, with the quickest way this device has to share it.
function invitation() {
  const link = `${location.origin}/?room=${code}`;
  const parts = [element("p", "", "Send this link to your friends:"), element("p", "link", link)];
  // Both exist only over https and on this computer.
  if (navigator.share) parts.push(button("Share", () => navigator.share({ url: link }).catch(() => {})));
  else if (navigator.clipboard) parts.push(button("Copy", () => navigator.clipboard.writeText(link)));
  return parts;
}

const credit = () => element("p", "credit",
  "Cards: Viterbo, 1850. Source gallica.bnf.fr / Bibliothèque nationale de France");

function panelParts(view, seats) {
  const invite = seats.includes("free") ? invitation() : [];
  if (view === null) {
    const start = button("Start", () => send({ type: "start" }), "main", seats.every(isPresent));
    return [...invite, ...(isHost ? [start] : [element("p", "", `Table ${code}`)]), credit()];
  }
  if (view.turn === null) {
    let title = view.cancelled ? "Hand cancelled"
      : `Hand over: you ${view.points[0]}, opponents ${view.points[1]}`;
    if (view.match_over) {
      title += view.score[0] > view.score[1] ? ". Your team wins the match!" : ". Your team loses the match.";
    }
    return [element("p", "", title), button(view.match_over ? "New match" : "Next hand",
      () => send({ move: view.move, type: "next" }), "main")];
  }
  if (view.trump_choices.length) {
    const suits = element("div", "suits");
    for (const [trump, cricca] of view.trump_choices) {
      const choice = button(image(`suit-${SUITS[trump]}`, "suit", ""),
        () => send({ move: view.move, type: "trump", trump, cricca }));
      choice.append(SUITS[trump] + (cricca ? " + cricca" : ""));
      suits.append(choice);
    }
    const cancel = button("Cancel the hand", () => send({ move: view.move, type: "cancel" }));
    return [element("p", "", "Choose trump"), suits, ...(view.can_cancel ? [cancel] : [])];
  }
  return invite;
}

// Slide an element between the places of two others; it ends where it already is on the page.
function slide(node, from, to, options) {
  const x = from.left + from.width / 2 - to.left - to.width / 2;
  const y = from.top + from.height / 2 - to.top - to.height / 2;
  const start = { transform: `translate(${x}px, ${y}px) scale(${from.width / to.width})` };
  return node.animate([start, { transform: "none" }], options);
}

const seatPlace = (seat) => byId(seat === 0 ? "status" : `player${seat}`).getBoundingClientRect();

const isStill = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// Move copies of the cards on the table to who won them; the real ones are removed by showTrick.
function takeTrick(seat) {
  if (isStill()) return;
  const winner = seatPlace(seat);
  for (const node of document.querySelectorAll(".slot .card")) {
    const place = node.getBoundingClientRect();
    const copy = node.cloneNode();
    copy.classList.add("taken");
    copy.style.cssText = `left:${place.left}px;top:${place.top}px;width:${place.width}px;height:${place.height}px`;
    document.body.append(copy);
    const x = winner.left + winner.width / 2 - place.left - place.width / 2;
    const y = winner.top + winner.height / 2 - place.top - place.height / 2;
    copy.animate([{}, { transform: `translate(${x}px, ${y}px) scale(0.3)`, opacity: 0 }],
      { duration: 500, easing: "ease-in" }).finished.finally(() => copy.remove());
  }
}

// Measure where the last card came from. It runs before drawing the new view, which removes that
// card, and returns the function that moves it after it is drawn.
function prepareMotion(before, view) {
  // Only a card just played moves: not a reloaded page, nor a change of seats.
  if (!before || !view || before.trump === null || view.move !== before.move + 1) return () => {};
  const seat = before.turn;
  // The card opens a trick: if the previous one is still there, it goes to who is playing now.
  if (view.trick.length === 1) takeTrick(seat);
  if (isStill()) return () => {};
  const card = view.trick.length ? view.trick.at(-1) : view.last_trick[1].at(-1);
  const inHand = byId("hand").querySelector(`[data-card="${card}"]`);
  const from = (inHand ?? byId(`player${seat}`).querySelector(".backs img:last-child"))
    ?.getBoundingClientRect();
  return () => {
    const node = byId(`slot${seat}`).firstElementChild;
    if (from && node) {
      slide(node, from, node.getBoundingClientRect(), { duration: 350, easing: "ease-out" });
    }
  };
}

function show(view, seats) {
  const move = prepareMotion(last?.[0], view);
  last = [view, seats];
  if (view === null) changingSeats = false;
  showPlayers(view, seats);
  showTrick(view);
  showBar(view);
  showHand(view);
  showStatus(statusText(view, seats), view?.turn === 0);
  showPanel(panelParts(view, seats), view?.trump_choices.length ? "" : "low");
  move();

  // The last trick of a hand stays, next to the result.
  clearTimeout(collecting);
  if (isTrickOver(view) && view.turn !== null) {
    collecting = setTimeout(() => {
      takeTrick(view.turn);
      collected = view.move;
      showTrick(view);
    }, TRICK_TIME);
  }
}

byId("seats-button").onclick = () => {
  changingSeats = !changingSeats;
  show(...last);
};

// The seat and its secret stay in this browser, so a reloaded page finds its place again.
const storageKey = () => `trionfo-${code}`;

function sit(seat) {
  // Not crypto.randomUUID: it is missing on plain http, as when playing over the home network.
  const token = Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-");
  localStorage.setItem(storageKey(), JSON.stringify({ seat, token }));
  connect();
}

function connect() {
  const { seat, token } = JSON.parse(localStorage.getItem(storageKey()));
  isHost = seat === 0;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws/${code}/${seat}?token=${token}`);
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.seats) show(message.view, message.seats);
  };
  socket.onclose = (event) => {
    if (event.code === 1000) {
      // Trying again would steal the seat back.
      clearTable("Seat opened in another page");
    } else if (event.code === 4001) {
      localStorage.removeItem(storageKey());
      chooseSeat();
    } else if (event.code === 4004) {
      noTable();
    } else {
      showStatus("Reconnecting...");
      setTimeout(connect, 2000);
    }
  };
}

function clearTable(status, panel = []) {
  last = null;
  clearTimeout(collecting);
  for (const id of ["player1", "player2", "player3", "hand"]) byId(id).replaceChildren();
  showTrick(null);
  showBar(null);
  byId("seats-button").hidden = true;
  showStatus(status);
  showPanel(panel, "low");
}

function noTable() {
  clearTable("This table does not exist any more",
    [button("New table", () => { location.search = ""; }, "main")]);
}

// Shown to who opens the link of a friend; it keeps asking, since the host may open more seats.
async function chooseSeat() {
  choosing = true;
  try {
    const response = await fetch(`/rooms/${encodeURIComponent(code)}`);
    const answer = await response.json();
    if (!choosing) return;  // A seat was clicked while the server was answering.
    if (response.status === 404) return noTable();
    const places = answer.free.map((seat) => button(
      seat === 2 ? "Partner of the host" : `${PLAYERS[seat]} of the host`,
      () => { choosing = false; sit(seat); }, "main"));
    clearTable(places.length ? "Choose your seat" : "No free seat: ask the host for one",
      places.length ? [...places, credit()] : []);
  } catch {
    showStatus("Reconnecting...");
  }
  setTimeout(() => { if (choosing) chooseSeat(); }, 2000);
}

async function openTable() {
  showStatus("Opening a table...");
  try {
    const response = await fetch("/rooms", { method: "POST" });
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.detail);
    code = answer.code;
    history.replaceState(null, "", `?room=${code}`);
    sit(0);
  } catch (error) {
    showStatus(`No table: ${error.message}. Reload the page to try again.`);
  }
}

if (!code) openTable();
else if (localStorage.getItem(storageKey())) connect();
else chooseSeat();

// Load every card now, or the first time each one is played it would appear late.
for (let card = 0; card < 40; card++) new Image().src = `/static/cards/${card}.webp`;

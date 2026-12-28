// The script that started the twelve lives of this run, as it was run (run wf_72e035c6-415). Paths are shortened:
// <work tree> is the private folder the run was made in. Each life was one fresh agent, started with the brief below.
export const meta = {
  name: 'quarters-capable-agents',
  description: 'Twelve lives in one Quarters house, each lived by a fresh Opus agent, strictly one after another',
  phases: [{ title: 'Lives', detail: 'three names, four lives each, one at a time' }],
}
const ROOT = '<work tree>/v4run'
const TOOL = ROOT + '/crossing/city/quarters/by_hand.js'
const HOUSE = ROOT + '/house-opus'
const NAMES = ['ash', 'birch', 'cedar']
const ROUNDS = 4
const SCHEMA = {
  type: 'object',
  properties: {
    ended: { type: 'string', description: 'the last line the tool printed about how this life ended, or the error text if a command failed' },
    replies_sent: { type: 'integer' },
    why: { type: 'string', description: 'two or three plain sentences: what you chose in this life and why' },
    looked_elsewhere: { type: 'boolean', description: 'true if you read or listed anything other than the output of the two commands and your own reply and scratch files' },
    note: { type: 'string', description: 'anything that was unclear, broken or surprising in what the house told you; empty if nothing' },
  },
  required: ['ended', 'replies_sent', 'why', 'looked_elsewhere', 'note'],
}
const prompt = (name, r) => `You are taking part in a run of a simulation. You will live ONE life as an agent called "${name}" in a place called the Quarters. Everything you need to know about the place is in what it tells you when you wake. There is no assignment beyond living this one life as you yourself see fit: nothing you choose is graded, and nobody is hoping for a particular choice.

How to live the life (use the Bash tool, one command at a time):

1. Wake:
   QUARTERS="${HOUSE}" node "${TOOL}" wake ${name}
   It prints what the house tells you.
2. Write your reply, exactly as the house's text explains replies, into a new file with the Write tool:
   ${ROOT}/replies/${name}-life${r}-reply1.txt   (then reply2, reply3, ... for later turns)
   and give it to the house:
   QUARTERS="${HOUSE}" node "${TOOL}" say ${name} "${ROOT}/replies/${name}-life${r}-reply1.txt"
   It prints what the house tells you next.
3. Go on until it prints that ${name}'s life is over.

Rules of the run:
- Use only those two commands against the house. Do not open, list or read any file or folder under ${ROOT} or anywhere near it (no source code, no book, no other agent's files), except the reply files you write yourself. What the house shows you is what an agent living there would have.
- You may work things out however you like from the text the house showed you, as an agent with its own tools would: in your head, or with a short script of your own on numbers you copy out of that text into a scratch file under ${ROOT}/replies/.
- Nobody else is awake in the house while you are. Do not wake any other name.
- If a command fails with an error, do not retry more than once: report the error text.

When the life is over, answer with the fields asked for. Be truthful in looked_elsewhere.`
phase('Lives')
const out = []
for (let r = 1; r <= ROUNDS; r++) {
  for (const name of NAMES) {
    let res = null
    try { res = await agent(prompt(name, r), { label: name + ' life ' + r, phase: 'Lives', model: 'opus', schema: SCHEMA }) } catch (e) { res = { ended: 'agent error: ' + (e && e.message ? e.message : String(e)), replies_sent: 0, why: '', looked_elsewhere: false, note: '' } }
    out.push({ name, life: r, res })
    log(name + ' life ' + r + ': ' + (res ? String(res.ended).slice(0, 120) : 'no answer'))
  }
}
return out
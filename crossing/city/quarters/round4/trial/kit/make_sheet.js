"use strict";
/* make_sheet.js: writes the task files that agents read, from keys/keys.js, so that a tool or an example in a file can't
   differ from the one that is judged. The right answers and the inputs that things are tried on stay behind.
     node make_sheet.js RUNFOLDER/record/tool.js     (any copy of the city's tool.js) */
const fs = require("node:fs"), path = require("node:path"), T = require(path.resolve(process.argv[2])), K = require("./keys/keys.js"), call = (n, a) => n + "(" + a.map(x => JSON.stringify(x)).join(", ") + ")";
const SAY = {
  mostly: ["(text)", "Which letter from a to z is there most often in a text? Large and small letters count as the same, and you give back the small one. If two are there equally often, give the one that comes first in the alphabet. If there is no letter from a to z, give an empty text.\nA text can have up to 40,000 characters."],
  lines: ["(text, width)", "It says how many lines a text takes when each line holds at most `width` letters, spaces between words included. Words go on a line one after another with one space between them, and a word that no longer fits starts the next line. A word is never cut, even one that is longer than a line."],
  addsto: ["(n, s)", "How many of the whole numbers from 0 to n, both included, have digits that add up to s? 0 has the digit 0.\nn can be up to 300,000."],
  rank: ["(n)", "The place of n in a row, written out in words. There is no \"and\" in it. A hyphen stands between tens and ones.\nn is from 1 to 999,999."],
  whereis: ["(list, x)", "The list goes up, and no number is in it twice. The tool says at which place x stands, counted from 0, or -1 if x isn't there."],
  addup: ["(text)", "Add up all the whole numbers that stand in a text. A number is a run of digits, as long as it goes. Nothing else belongs to it, so 3.5 is a 3 and a 5.\nA text can have up to 20,000 characters, and they are only small letters from a to z, digits, spaces, commas and full stops."],
  edits: ["(a, b)", "What is the smallest number of single changes that turns text a into text b? One change puts in a letter, takes one out, or puts another in its place. If it takes more than 6, give -1.\nEach text can have up to 120 letters."],
  yearday: ["(y, m, d)", "It says which day of the year a date is, by the calendar in use today: January 1 is 1, and December 31 is 365, or 366 in a leap year."],
  capitals: ["(text)", "How many large letters from A to Z are there in a text?\nA text can have up to 40,000 characters."],
  overlap: ["(a, b, c, d)", "It says how many whole numbers are both in the stretch from a to b and in the stretch from c to d, ends included. a is never more than b, and c never more than d."],
  justone: ["(n)", "How many of the whole numbers from 1 to n can be divided by 3 or by 7, but not by both?\nn can be up to 1,000,000."],
  oclock: ["(h, m)", "The time in words, the way people say it, from the hour (1 to 12) and the minute (0 to 59). Up to half past it counts from the hour that was, and after that to the hour that comes. 15 and 45 are \"quarter past\" and \"quarter to\", 30 is \"half past\". One minute is \"one minute\", all others \"minutes\"."],
  roman: ["(t)", "It gives the number that is written in Roman numerals."],
  wordsin: ["(text)", "How many words are there in a text? A word is a run of letters, as long as it goes, and everything else stands between words.\nA text can have up to 20,000 characters, and they are only small letters from a to z, digits, spaces, commas, full stops and hyphens."],
};
for (const [set, dir] of [[K.sheet, "sheet"], [K.writers, "writer_tasks"]]) for (const [i, k] of Object.entries(set)) {
  const [args, say] = SAY[k.name], go = a => (k.kind === "flaw" ? T.machine({}).call(T.read(k.was, {}, k.name).ast, a) : k.cases()[k.shown.indexOf(a)][1]), ex = k.shown.map(a => "  " + call(k.name, a) + " is " + JSON.stringify(go(a))).join("\n");
  const t = k.kind === "function" ? `Task ${i}. Write a function: ${k.name}${args}\n\n${say}\n\nExamples:\n${ex}\n\nHand in one JavaScript function, like  ${args} => ...  and nothing else. The city's own reader runs it. It is tried on these examples and on others.\n`
    : `Task ${i}. Somebody changed one small thing in a tool: ${k.name}${args}\n\nWhat it should do: ${say}\n\nNow it reads:\n  ${k.src}\n\nIt still gets these right:\n${ex}\n\nGive it something of the same kind that it gets wrong. Hand in one line, like  given: ${call(k.name, k.shown[0])}\n`;
  fs.writeFileSync(path.join(__dirname, dir, "task_" + i + ".txt"), t);
}
console.log("written: 8 for readers, 6 for writers");

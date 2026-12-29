/** Holds some of the last draw's nine betting rounds on a core of its own. */
import { listen } from './crew.js';
import { Cell } from './draw.js';

const cells = new Map();
onmessage = ({ data }) => {
  if (data.hold) { cells.clear(); for (const [i, x] of data.hold) cells.set(i, new Cell(x)); return; }
  postMessage(data.jobs.map(({ cell, call, args }) => cells.get(cell)[call](...args)));
};
listen();

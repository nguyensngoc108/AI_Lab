export function verifyCount(text, candidate) {
  let count = 0;
  let nonblank = false;
  for (const character of text + '\n') {
    if (character === '\n') {
      if (nonblank) count++;
      nonblank = false;
    } else if (character.trim() !== '') {
      nonblank = true;
    }
  }
  if (!Number.isSafeInteger(candidate) || candidate !== count) {
    throw new Error('verification_failed');
  }
  return count;
}

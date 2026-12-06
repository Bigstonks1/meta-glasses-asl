import { useCallback, useLayoutEffect, useRef, useState } from 'react';

/**
 * State from a pure reducer that also returns effects as data. dispatch() applies the event and
 * hands each effect to `run`, which does the I/O and dispatches the outcome as a new event.
 */
export function useEffectReducer<S, E, F>(
  reduce: (state: S, event: E) => [S, F[]],
  initial: () => S,
  run: (effect: F, dispatch: (event: E) => void) => void,
): [S, (event: E) => void] {
  const [state, setState] = useState(initial);
  const current = useRef(state);
  const runner = useRef(run);
  const self = useRef<(event: E) => void>(() => {});
  const dispatch = useCallback(
    (event: E) => {
      const [next, effects] = reduce(current.current, event);
      current.current = next;
      setState(next);
      for (const effect of effects) runner.current(effect, self.current);
    },
    [reduce],
  );
  useLayoutEffect(() => {
    runner.current = run;
    self.current = dispatch;
  });
  return [state, dispatch];
}

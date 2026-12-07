import { useCallback, useEffect, useState } from 'react';

import { ApiError, type ApiClient, getHealth } from '../../api/client';

export type HealthState = 'checking' | 'ready' | 'no_model' | 'unauthorized' | 'offline';

export const HEALTH_TEXT: Record<HealthState, string> = {
  checking: 'Checking server',
  ready: 'Server ready',
  no_model: 'Server up, no model loaded',
  unauthorized: 'Check API key in Settings',
  offline: "Can't reach server",
};

const POLL_MS = 15000;

/** GET /v1/health on mount, every 15 s, and on demand; never while `enabled` is false (the phone recognizes). */
export function useHealth(client: ApiClient, enabled = true): { state: HealthState; refresh: () => void } {
  const [state, setState] = useState<HealthState>('checking');

  const check = useCallback(() => {
    getHealth(client)
      .then((h) => setState(h.model_loaded && h.status === 'ok' ? 'ready' : 'no_model'))
      .catch((e: unknown) => setState(e instanceof ApiError && e.status === 401 ? 'unauthorized' : 'offline'));
  }, [client]);

  useEffect(() => {
    if (!enabled) return;
    check();
    const id = setInterval(check, POLL_MS);
    return () => clearInterval(id);
  }, [check, enabled]);

  const refresh = useCallback(() => {
    if (!enabled) return;
    setState('checking');
    check();
  }, [check, enabled]);

  return { state, refresh };
}

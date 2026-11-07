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

/** GET /v1/health on mount, every 15 s, and on demand. */
export function useHealth(client: ApiClient): { state: HealthState; refresh: () => void } {
  const [state, setState] = useState<HealthState>('checking');

  const check = useCallback(() => {
    getHealth(client)
      .then((h) => setState(h.model_loaded && h.status === 'ok' ? 'ready' : 'no_model'))
      .catch((e: unknown) => setState(e instanceof ApiError && e.status === 401 ? 'unauthorized' : 'offline'));
  }, [client]);

  useEffect(() => {
    check();
    const id = setInterval(check, POLL_MS);
    return () => clearInterval(id);
  }, [check]);

  const refresh = useCallback(() => {
    setState('checking');
    check();
  }, [check]);

  return { state, refresh };
}

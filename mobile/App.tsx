import { StatusBar } from 'expo-status-bar';
import { useEffect, useMemo, useState } from 'react';
import { StyleSheet, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import { createApiClient } from './src/api/client';
import { RecognizeScreen } from './src/features/recognize/RecognizeScreen';
import { SettingsScreen } from './src/features/settings/SettingsScreen';
import { type Settings, loadSettings, saveSettings } from './src/features/settings/settings';
import { uuidv4 } from './src/features/telemetry/uuid';
import { type Batch, TrialsScreen, newBatch } from './src/features/trials/TrialsScreen';
import { color } from './src/ui/tokens';

export default function App() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [screen, setScreen] = useState<'recognize' | 'settings' | 'trials'>('recognize');
  const sessionId = useMemo(() => uuidv4(), []);
  // Kept here so leaving the Trials screen doesn't lose the running batch.
  const [batch, setBatch] = useState<Batch>(() => newBatch());

  useEffect(() => {
    loadSettings().then(setSettings);
  }, []);

  const client = useMemo(
    () => (settings ? createApiClient({ baseUrl: settings.serverUrl, apiKey: settings.apiKey }) : null),
    [settings],
  );

  return (
    <SafeAreaProvider>
      <StatusBar style="auto" />
      <View style={styles.root}>
        {!settings || !client ? null : screen === 'settings' ? (
          <SafeAreaView style={styles.root}>
            <SettingsScreen
              initial={settings}
              onCancel={() => setScreen('recognize')}
              onSave={(next) => {
                setSettings(next);
                saveSettings(next).catch(() => {});
                setScreen('recognize');
              }}
            />
          </SafeAreaView>
        ) : screen === 'trials' ? (
          <TrialsScreen
            client={client}
            settings={settings}
            batch={batch}
            setBatch={setBatch}
            onNetworkChange={(network) => {
              const next = { ...settings, network };
              setSettings(next);
              saveSettings(next).catch(() => {});
            }}
            onBack={() => setScreen('recognize')}
          />
        ) : (
          <RecognizeScreen
            client={client}
            settings={settings}
            sessionId={sessionId}
            onOpenSettings={() => setScreen('settings')}
            onOpenTrials={() => setScreen('trials')}
          />
        )}
      </View>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: color.paper },
});

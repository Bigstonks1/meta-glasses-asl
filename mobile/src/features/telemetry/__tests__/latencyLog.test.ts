import type { LatencyReport } from '../../../api/client';
import { memoryStorage } from '../../../test/memoryStorage';
import { latencyCsv, latencyLog, type SavedLatency } from '../latencyLog';

const report = (id: string, extra: Partial<LatencyReport> = {}): LatencyReport => ({
  request_id: id,
  source: 'glasses',
  mode: 'push',
  capture_start_ms_epoch: 1000,
  capture_end_ms_epoch: 3000,
  request_sent_ms_epoch: 3010,
  response_received_ms_epoch: 3150,
  ...extra,
});
const saved = (id: string): SavedLatency => ({ model_id: 'm-int8', report: report(id) });

it('reports appended at the same time are all kept, in order', async () => {
  const log = latencyLog(memoryStorage());

  await Promise.all(['a', 'b', 'c'].map((id) => log.append(saved(id))));

  expect((await log.list()).map((r) => r.report.request_id)).toEqual(['a', 'b', 'c']);
});

it('keeps only the newest records past the limit', async () => {
  const log = latencyLog(memoryStorage(), 2);

  for (const id of ['a', 'b', 'c']) await log.append(saved(id));

  expect((await log.list()).map((r) => r.report.request_id)).toEqual(['b', 'c']);
});

it('unreadable saved data is dropped, and logging goes on', async () => {
  const storage = memoryStorage();
  storage.items.set('glasssign.latencyLog.v1', '[{"model_id": "x", "report": {"request_id": 5}}, "junk"');
  const log = latencyLog(storage);

  await log.append(saved('a'));

  expect(await log.list()).toEqual([saved('a')]);
});

it('clear removes every record', async () => {
  const log = latencyLog(memoryStorage());
  await log.append(saved('a'));

  await log.clear();

  expect(await log.list()).toEqual([]);
});

it('the CSV has one row per report, with sign end to speech and send to answer', () => {
  const records = [
    { model_id: 'm-fp32', report: report('r1', { tts_start_ms_epoch: 3400, session_id: 's', frame_count: 30 }) },
    { model_id: 'm-int8', report: report('r2', { mode: 'stream', segment_id: 'seg_1' }) },
  ];

  const lines = latencyCsv(records).split('\n');

  expect(lines[0]).toBe(
    'model_id,mode,source,network,session_id,request_id,segment_id,capture_start_ms_epoch,capture_end_ms_epoch,' +
      'request_sent_ms_epoch,response_received_ms_epoch,tts_start_ms_epoch,e2e_ms,response_ms,frame_count',
  );
  expect(lines[1]).toBe('m-fp32,push,glasses,,s,r1,,1000,3000,3010,3150,3400,400,140,30');
  expect(lines[2]).toBe('m-int8,stream,glasses,,,r2,seg_1,1000,3000,3010,3150,,,140,');
});

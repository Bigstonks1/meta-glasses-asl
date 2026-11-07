/** Web: fetch the (bundled or data:) URI into a Blob and attach it as a JPEG file part. Returns its size. */
export async function appendJpeg(form: FormData, field: string, uri: string, name: string): Promise<number | undefined> {
  const blob = await (await fetch(uri)).blob();
  form.append(field, new Blob([blob], { type: 'image/jpeg' }), name);
  return blob.size;
}

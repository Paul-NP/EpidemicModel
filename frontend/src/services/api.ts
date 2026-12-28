import { Model } from '@/types/model';

const API_BASE = '/api';

export async function verifyModel(model: Model): Promise<{ passed: boolean; errors: string[] }> {
  const response = await fetch(`${API_BASE}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(model),
  });
  if (!response.ok) throw new Error('Ошибка верификации');
  return response.json();
}

export async function computeModel(model: Model): Promise<string> {
  const response = await fetch(`${API_BASE}/compute`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(model),
  });
  if (!response.ok) throw new Error('Ошибка вычисления модели');
  const data = await response.json();
  return data.csv_data;
}

export async function getPng(model: Model): Promise<Blob> {
  const response = await fetch(`${API_BASE}/get_png`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(model),
  });
  if (!response.ok) throw new Error('Ошибка получения PNG');
  return response.blob();
}

export async function getTex(model: Model): Promise<string> {
  const response = await fetch(`${API_BASE}/get_tex`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(model),
  });
  if (!response.ok) throw new Error('Ошибка получения LaTeX');
  return response.text();
}

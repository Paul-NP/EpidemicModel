import { Model } from '@/types/model';

export interface VerificationError {
  message: string;
  severity: 'error' | 'warning';
}

export function verifyModelStructure(model: Model): VerificationError[] {
  const errors: VerificationError[] = [];

  // 1. Изолированные узлы
  const allNodeIds = new Set<string>();
  model.stages.forEach((s) => allNodeIds.add(s.name));

  // 3. Наличие потоков
  if (model.flows.length === 0) {
    errors.push({ message: 'В модели должен быть хотя бы один узел-поток', severity: 'error' });
  }

  // 5. Заполненность: все стадии имеют название и стартовую численность
  for (const stage of model.stages) {
    if (!stage.name || stage.name.trim() === '') {
      errors.push({ message: 'У стадии пустое название', severity: 'error' });
    }
    if (stage.num === undefined || stage.num === null) {
      errors.push({ message: `У стадии "${stage.name}" не указана стартовая численность`, severity: 'error' });
    }
  }

  // 6. Диапазоны: вес потока ∈ [0, 1]
  for (let i = 0; i < model.flows.length; i++) {
    const flow = model.flows[i];
    const weight = parseFloat(String(flow.factor));
    if (!isNaN(weight) && (weight < 0 || weight > 1)) {
      errors.push({
        message: `Вес потока #${i + 1} (${flow.factor}) должен быть в диапазоне [0, 1]`,
        severity: 'error',
      });
    }
  }

  // 7. Доли выходов: сумма = 1 (проверяется на уровне UI)

  // 8. Индуцированность: если активна, должна быть хотя бы одна индуцирующая стадия
  // Проверяется на уровне UI (nodes)

  return errors;
}

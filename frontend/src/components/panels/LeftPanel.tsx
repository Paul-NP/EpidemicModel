import { useState, useCallback } from 'react';
import { useModelStore } from '@/store/model-store';
import { useFlowStore } from '@/store/flow-store';
import { useUIStore } from '@/store/ui-store';
import { toast } from 'react-hot-toast';
import { verifyModel, computeModel } from '@/services/api';
import { flowToModel } from '@/utils/serialization';
import { Model } from '@/types/model';
import type { ModelNode } from '@/types/flow';
import { RenderedLatex } from '@/components/ui/RenderedLatex';

export function LeftPanel() {
  const model = useModelStore((s) => s.model);
  const setMetadata = useModelStore((s) => s.setMetadata);
  const factors = useModelStore((s) => s.model.factors);
  const addFactor = useModelStore((s) => s.addFactor);
  const removeFactor = useModelStore((s) => s.removeFactor);
  const updateFactor = useModelStore((s) => s.updateFactor);
  const isDirty = useModelStore((s) => s.isDirty);
  const markClean = useModelStore((s) => s.markClean);
  const markDirty = useModelStore((s) => s.markDirty);

  const nodes = useFlowStore((s) => s.nodes);
  const edges = useFlowStore((s) => s.edges);

  const uiState = useUIStore((s) => s);
  const setActiveTab = useUIStore((s) => s.setActiveTab);

  const [newFactorName, setNewFactorName] = useState('');
  const [newFactorLatex, setNewFactorLatex] = useState('');
  // Локальное состояние для редактирования значений коэффициентов
  const [editingValue, setEditingValue] = useState<Record<string, string>>({});

  const handleAddFactor = () => {
    if (!newFactorName.trim()) {
      toast.error('Введите имя коэффициента');
      return;
    }
    if (factors.some((f) => f.name === newFactorName)) {
      toast.error('Коэффициент с таким именем уже существует');
      return;
    }
    addFactor({ name: newFactorName, latex: newFactorLatex || newFactorName });
    setNewFactorName('');
    setNewFactorLatex('');
    markDirty();
    toast.success(`Коэффициент "${newFactorName}" добавлен`);
  };

  const handleRemoveFactor = (name: string) => {
    if (confirm(`Удалить коэффициент "${name}"? Все места использования будут очищены.`)) {
      removeFactor(name);
      markDirty();
      toast.success(`Коэффициент "${name}" удалён`);
    }
  };

  const handleRunModel = useCallback(async () => {
    if (nodes.length === 0) {
      toast.error('Добавьте узлы в холст перед запуском модели');
      return;
    }
    try {
      const modelData = flowToModel(nodes as ModelNode[], edges, model.factors);
      const fullModel: Model = {
        ...modelData,
        name: model.name,
        duration: model.duration,
        timeUnit: model.timeUnit,
      };
      // Сначала запускаем верификацию
      const verifyResult = await verifyModel(fullModel);
      if (!verifyResult.passed) {
        uiState.setVerificationResult(verifyResult);
        toast.error(`Верификация не пройдена: ${verifyResult.errors.length} ошибок`);
        return;
      }
      // Если верификация прошла — запускаем модель
      const csvData = await computeModel(fullModel);
      uiState.setResultsData(csvData);
      uiState.setVerificationResult({ passed: true, errors: [] });
      markClean();
      setActiveTab('results');
      toast.success('Модель запущена');
    } catch {
      toast.error('Ошибка запуска модели');
    }
  }, [nodes, edges, model, uiState, markClean, setActiveTab]);

  const handleVerify = useCallback(async () => {
    if (nodes.length === 0) {
      toast.error('Добавьте узлы в холст перед верификацией');
      return;
    }
    try {
      const modelData = flowToModel(nodes as ModelNode[], edges, model.factors);
      const fullModel: Model = {
        ...modelData,
        name: model.name,
        duration: model.duration,
        timeUnit: model.timeUnit,
      };
      const result = await verifyModel(fullModel);
      uiState.setVerificationResult(result);
      if (result.passed) {
        toast.success('Верификация пройдена');
      } else {
        toast.error(`Найдено ошибок: ${result.errors.length}`);
      }
    } catch {
      toast.error('Ошибка верификации');
    }
  }, [nodes, edges, model, uiState]);

  // Зафиксировать значение коэффициента при потере фокуса
  const commitFactorValue = useCallback(
    (name: string, raw: string) => {
      const val = parseFloat(raw.replace(',', '.'));
      if (!raw || isNaN(val) || val <= 0) {
        // Некорректное — сбрасываем на 1
        updateFactor(name, { value: 1 });
        markDirty();
      } else {
        updateFactor(name, { value: val });
        markDirty();
      }
      setEditingValue((prev) => {
        const copy = { ...prev };
        delete copy[name];
        return copy;
      });
    },
    [updateFactor, markDirty]
  );

  return (
    <div className="w-72 bg-white border-r border-gray-200 flex flex-col overflow-y-auto">
      {/* Общие настройки */}
      <div className="p-4 border-b border-gray-200">
        <h3 className="font-semibold text-gray-800 mb-3 text-sm">Общие настройки</h3>

        <div className="space-y-3">
          <div>
            <label className="text-xs text-gray-500 block mb-1">Название модели</label>
            <input
              type="text"
              value={model.name}
              onChange={(e) => setMetadata({ name: e.target.value })}
              className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
            />
          </div>

          <div>
            <label className="text-xs text-gray-500 block mb-1">Описание</label>
            <textarea
              value={model.description || ''}
              onChange={(e) => setMetadata({ description: e.target.value })}
              className="w-full border border-gray-300 rounded px-2 py-1 text-sm resize-none"
              rows={2}
            />
          </div>

          <div>
            <label className="text-xs text-gray-500 block mb-1">Длительность моделирования</label>
            <input
              type="number"
              min={1}
              value={model.duration}
              onChange={(e) => {
                const val = parseInt(e.target.value) || 100;
                setMetadata({ duration: val });
                markDirty();
              }}
              className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
            />
          </div>

          <div>
            <label className="text-xs text-gray-500 block mb-1">Единицы времени</label>
            <input
              type="text"
              value={model.timeUnit || ''}
              onChange={(e) => {
                setMetadata({ timeUnit: e.target.value });
                markDirty();
              }}
              className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
            />
          </div>
        </div>
      </div>

      {/* Коэффициенты */}
      <div className="p-4 border-b border-gray-200 flex-1">
        <h3 className="font-semibold text-gray-800 mb-3 text-sm">Коэффициенты</h3>

        {/* Список коэффициентов */}
        <div className="space-y-2 mb-3">
          {factors.length === 0 && (
            <p className="text-xs text-gray-400 italic">Нет коэффициентов</p>
          )}
          {factors.map((factor) => {
            // Показываем локальное состояние ввода или значение из store
            const displayValue = editingValue[factor.name] ?? String(factor.value);

            return (
              <div
                key={factor.name}
                className="bg-gray-50 rounded px-2 py-2 border border-gray-200 space-y-1.5"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-mono text-gray-800 truncate">
                      {factor.name}
                    </span>
                    <span className="text-xs text-gray-400 whitespace-nowrap">
                      <RenderedLatex latex={factor.latex} />
                    </span>
                  </div>
                  <button
                    onClick={() => handleRemoveFactor(factor.name)}
                    className="text-red-400 hover:text-red-600 ml-2 text-xs"
                    title="Удалить"
                  >
                    ✕
                  </button>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-gray-500 whitespace-nowrap">Значение:</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    value={displayValue}
                    onChange={(e) => {
                      setEditingValue((prev) => ({
                        ...prev,
                        [factor.name]: e.target.value,
                      }));
                    }}
                    onBlur={(e) => {
                      commitFactorValue(factor.name, e.target.value);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        commitFactorValue(factor.name, (e.target as HTMLInputElement).value);
                        (e.target as HTMLInputElement).blur();
                      }
                    }}
                    className="flex-1 border border-gray-300 rounded px-2 py-1 text-sm"
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Добавление коэффициента */}
        <div className="space-y-2">
          <input
            type="text"
            value={newFactorName}
            onChange={(e) => setNewFactorName(e.target.value)}
            placeholder="Имя коэффициента"
            className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
          />
          <input
            type="text"
            value={newFactorLatex}
            onChange={(e) => setNewFactorLatex(e.target.value)}
            placeholder="LaTeX"
            className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
          />
          <button
            onClick={handleAddFactor}
            className="w-full bg-blue-500 text-white py-1.5 rounded text-sm hover:bg-blue-600"
          >
            Добавить коэффициент
          </button>
        </div>
      </div>

      {/* Индикатор и кнопки */}
      <div className="p-4 mt-auto">
        <div className="flex items-center gap-2 mb-3">
          <div
            className={`w-2.5 h-2.5 rounded-full ${
              isDirty ? 'bg-yellow-400' : 'bg-green-500'
            }`}
          />
          <span className="text-xs text-gray-600">
            {isDirty ? 'результаты устарели' : 'результаты актуальны'}
          </span>
        </div>

        <button
          onClick={handleRunModel}
          className="w-full bg-green-500 text-white py-2 rounded text-sm font-semibold hover:bg-green-600 mb-2"
        >
          Запустить модель
        </button>

        <button
          onClick={handleVerify}
          className="w-full bg-blue-500 text-white py-2 rounded text-sm font-semibold hover:bg-blue-600"
        >
          Верификация
        </button>

        {/* Результаты верификации */}
        {uiState.verificationResult && (
          <div className="mt-3 p-2 bg-gray-50 border border-gray-200 rounded text-xs">
            <div className={`font-semibold mb-1 ${
              uiState.verificationResult.passed ? 'text-green-600' : 'text-red-600'
            }`}>
              {uiState.verificationResult.passed ? '✓ Верификация пройдена' : '✕ Ошибки верификации'}
            </div>
            {!uiState.verificationResult.passed && (
              <ul className="list-disc list-inside text-gray-600 max-h-32 overflow-y-auto">
                {uiState.verificationResult.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

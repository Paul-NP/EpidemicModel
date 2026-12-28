import { useRef } from 'react';
import { useFlowStore } from '@/store/flow-store';
import { useModelStore } from '@/store/model-store';
import { ValueInput } from '@/components/ui/ValueInput';

export function RightPanel() {
  const selectedNodeIds = useFlowStore((s) => s.selectedNodeIds);
  const nodes = useFlowStore((s) => s.nodes);
  const updateNodeData = useFlowStore((s) => s.updateNodeData);
  const factors = useModelStore((s) => s.model.factors);

  // Мемоизируем имена коэффициентов через useRef, чтобы не создавать новый массив
  const factorNamesRef = useRef<string[]>([]);
  if (factors.length !== factorNamesRef.current.length) {
    factorNamesRef.current = factors.map(f => f.name);
  }
  const factorNames = factorNamesRef.current;

  // Находим выбранный flow-узел с индуцированностью
  const selectedFlowNode = nodes.find(
    (n) => selectedNodeIds.includes(n.id) && n.type === 'flow' && n.data.inducibility
  );

  if (!selectedFlowNode) {
    return (
      <div className="w-64 bg-white border-l border-gray-200 p-4">
        <p className="text-xs text-gray-400 italic">
          Выберите узел-поток с включённой индуцированностью
        </p>
      </div>
    );
  }

  const data = selectedFlowNode.data as any;
  const inducingStages = data.inducingStages || [];

  return (
    <div className="w-64 bg-white border-l border-gray-200 flex flex-col overflow-y-auto">
      <div className="p-4 border-b border-gray-200">
        <h3 className="font-semibold text-gray-800 text-sm">Индуцированность</h3>
      </div>

      <div className="p-4">
        <p className="text-xs text-gray-500 mb-3">
          Список индуцирующих стадий и их коэффициенты
        </p>

        {inducingStages.length > 0 ? (
          <div className="space-y-2">
            {inducingStages.map((stage: any, index: number) => (
              <div
                key={index}
                className="bg-gray-50 rounded px-2 py-2 border border-gray-200"
              >
                <div className="text-sm font-medium text-gray-700 mb-1">
                  {stage.stageName}
                </div>
                <ValueInput
                  value={stage.coefficient ?? ''}
                  onChange={(val) => {
                    const updated = [...inducingStages];
                    updated[index] = { ...updated[index], coefficient: val };
                    updateNodeData(selectedFlowNode.id, { inducingStages: updated });
                  }}
                  coefficients={factorNames}
                  placeholder="Число или имя коэффициента"
                />
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-gray-400 italic">
            Нет индуцирующих стадий. Добавьте связь между красными портами.
          </p>
        )}

        <div className="mt-4 text-xs text-gray-500">
          <p>Для удаления связи — удалите её на холсте.</p>
        </div>
      </div>
    </div>
  );
}

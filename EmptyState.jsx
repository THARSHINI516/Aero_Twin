import { Inbox } from 'lucide-react'

export default function EmptyState({ message = 'No data available.' }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-16 text-slate-500">
      <Inbox size={36} />
      <p className="text-sm">{message}</p>
    </div>
  )
}

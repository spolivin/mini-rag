import { useEffect, useState } from 'react'
import { errorMessage, listDocuments, type StoredDocument } from './api'
import Chat from './components/Chat'
import Documents from './components/Documents'

function App() {
  // The document list is shared by the Ask and Documents sections
  const [documents, setDocuments] = useState<StoredDocument[] | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  // Reload after an upload or delete
  async function refreshDocuments() {
    try {
      setDocuments(await listDocuments())
      setLoadError(null)
    } catch (e) {
      setLoadError(errorMessage(e))
    }
  }

  // Initial load
  useEffect(() => {
    let ignore = false
    listDocuments()
      .then((docs) => {
        if (!ignore) setDocuments(docs)
      })
      .catch((e) => {
        if (!ignore) setLoadError(errorMessage(e))
      })
    return () => {
      ignore = true
    }
  }, [])

  // Documents the chat is restricted to (empty = all). Ids of deleted documents are ignored.
  const [selected, setSelected] = useState<string[]>([])
  const selectedIds = selected.filter((id) => documents?.some((doc) => doc.doc_id === id))

  function toggleSelected(docId: string) {
    setSelected((current) =>
      current.includes(docId) ? current.filter((id) => id !== docId) : [...current, docId],
    )
  }

  return (
    <div className="app">
      <header className="app-header">
        <picture>
          <source srcSet="/logo-for-dark-bg.svg" media="(prefers-color-scheme: dark)" />
          <img className="logo" src="/logo-for-light-bg.svg" alt="" width="48" height="48" />
        </picture>
        <div>
          <h1>MiniRAG</h1>
          <p className="tagline">Chat with your documents</p>
        </div>
      </header>
      <div className="layout">
        <Documents
          documents={documents}
          loadError={loadError}
          selectedIds={selectedIds}
          onToggle={toggleSelected}
          onChange={refreshDocuments}
        />
        <Chat documents={documents ?? []} selectedIds={selectedIds} />
      </div>
    </div>
  )
}

export default App

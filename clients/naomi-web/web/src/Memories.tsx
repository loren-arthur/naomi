import { useEffect, useMemo, useState } from "react";
import {
  Badge,
  Box,
  Flex,
  Heading,
  IconButton,
  ScrollArea,
  Text,
  TextField,
} from "@radix-ui/themes";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { listMemories, readMemory } from "./api";
import type { MemoryDoc, MemoryEntry } from "./api";
import { useIsMobile } from "./use-media";

export function Memories() {
  const [entries, setEntries] = useState<MemoryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [doc, setDoc] = useState<MemoryDoc | null>(null);
  const [docErr, setDocErr] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const isMobile = useIsMobile();

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listMemories()
      .then((rows) => {
        if (cancelled) return;
        setEntries(rows);
        setErr(null);
        if (rows.length > 0 && !selected) {
          setSelected(rows[0].name);
        }
      })
      .catch((e) => !cancelled && setErr(String(e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selected) {
      setDoc(null);
      return;
    }
    let cancelled = false;
    setDocErr(null);
    readMemory(selected)
      .then((d) => !cancelled && setDoc(d))
      .catch((e) => !cancelled && setDocErr(String(e)));
    return () => {
      cancelled = true;
    };
  }, [selected]);

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return entries;
    return entries.filter((e) =>
      [e.name, e.title ?? "", e.description ?? "", e.type ?? ""]
        .some((s) => s.toLowerCase().includes(q)),
    );
  }, [entries, filter]);

  // On mobile, switch between list and doc view; selecting an entry pushes
  // the doc, the back button returns to the list.
  const showList = !isMobile || !selected;
  const showDoc = !isMobile || !!selected;

  return (
    <Flex className="h-full min-h-0">
      <Box
        style={{
          width: isMobile ? "100%" : 320,
          borderRight: isMobile ? "none" : "1px solid var(--gray-5)",
          background: "var(--gray-1)",
          display: showList ? "flex" : "none",
        }}
        className="flex-col min-h-0"
      >
        <Box p="3" style={{ borderBottom: "1px solid var(--gray-4)" }}>
          <TextField.Root
            size="2"
            placeholder="Search memories…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
          <Box mt="2">
            <Text size="1" color="gray">
              {loading ? "loading…" : `${filtered.length} of ${entries.length}`}
            </Text>
          </Box>
        </Box>
        <ScrollArea className="flex-1 min-h-0">
          {err && (
            <Box p="3">
              <Text size="2" color="ruby">
                {err}
              </Text>
            </Box>
          )}
          {!loading && !err && entries.length === 0 && (
            <Box p="3">
              <Text size="2" color="gray">
                No memories yet. naomi writes them here as the corpus grows.
              </Text>
            </Box>
          )}
          <Flex direction="column">
            {filtered.map((e) => (
              <button
                key={e.name}
                onClick={() => setSelected(e.name)}
                className="text-left"
                style={{
                  padding: "10px 14px",
                  background:
                    selected === e.name ? "var(--accent-3)" : "transparent",
                  borderBottom: "1px solid var(--gray-3)",
                  border: "none",
                  cursor: "pointer",
                  width: "100%",
                  color: "inherit",
                }}
              >
                <Text
                  size="2"
                  weight="medium"
                  as="div"
                  style={{
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {e.title ?? e.name.replace(/\.md$/, "")}
                </Text>
                <Flex gap="1" align="center" mt="1" wrap="wrap">
                  {e.type && (
                    <Badge size="1" variant="soft" color={typeColor(e.type)}>
                      {e.type}
                    </Badge>
                  )}
                  <Text size="1" color="gray" style={{ fontFamily: "monospace" }}>
                    {e.name}
                  </Text>
                </Flex>
                {e.description && (
                  <Box mt="1">
                    <Text
                      size="1"
                      color="gray"
                      as="div"
                      style={{
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        display: "-webkit-box",
                        WebkitLineClamp: 2,
                        WebkitBoxOrient: "vertical",
                      }}
                    >
                      {e.description}
                    </Text>
                  </Box>
                )}
              </button>
            ))}
          </Flex>
        </ScrollArea>
      </Box>

      <Box
        className="flex-1 min-h-0 flex flex-col"
        style={{
          display: showDoc ? "flex" : "none",
          width: isMobile ? "100%" : undefined,
        }}
      >
        {docErr && (
          <Box p="4">
            <Text color="ruby">{docErr}</Text>
          </Box>
        )}
        {!doc && !docErr && (
          <Flex align="center" justify="center" className="flex-1">
            <Text color="gray">
              {entries.length === 0 ? "No memories" : "Select a memory"}
            </Text>
          </Flex>
        )}
        {doc && (
          <MemoryView
            doc={doc}
            onBack={isMobile ? () => setSelected(null) : undefined}
          />
        )}
      </Box>
    </Flex>
  );
}

function MemoryView({ doc, onBack }: { doc: MemoryDoc; onBack?: () => void }) {
  const fm = (doc.frontmatter ?? {}) as Record<string, unknown>;
  const title = (fm.name as string) ?? doc.name.replace(/\.md$/, "");
  const description = fm.description as string | undefined;
  const kind = fm.type as string | undefined;
  return (
    <Flex direction="column" className="h-full min-h-0">
      <Box
        px={{ initial: "3", md: "5" }}
        py="3"
        style={{ borderBottom: "1px solid var(--gray-4)", background: "var(--gray-1)" }}
      >
        <Flex align="center" gap="2" wrap="wrap">
          {onBack && (
            <IconButton
              variant="soft"
              size="1"
              onClick={onBack}
              aria-label="back to list"
            >
              ‹
            </IconButton>
          )}
          <Heading size="4" style={{ wordBreak: "break-word" }}>
            {title}
          </Heading>
          {kind && (
            <Badge size="2" variant="soft" color={typeColor(kind)}>
              {kind}
            </Badge>
          )}
        </Flex>
        {description && (
          <Text size="2" color="gray" as="p" mt="1">
            {description}
          </Text>
        )}
        <Text size="1" color="gray" mt="2" style={{ fontFamily: "monospace" }}>
          memories/{doc.name}
        </Text>
      </Box>
      <ScrollArea className="flex-1 min-h-0">
        <Box
          px={{ initial: "3", md: "5" }}
          py="4"
          className="md-body"
          style={{ maxWidth: 820 }}
        >
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{doc.body}</ReactMarkdown>
        </Box>
      </ScrollArea>
    </Flex>
  );
}

function typeColor(
  t: string,
):
  | "iris"
  | "amber"
  | "ruby"
  | "green"
  | "gray"
  | "blue" {
  switch (t) {
    case "user":
      return "iris";
    case "feedback":
      return "amber";
    case "project":
      return "green";
    case "reference":
      return "blue";
    default:
      return "gray";
  }
}

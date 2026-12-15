-- Optional cloud history for SubTell.
-- Run once in the Supabase dashboard: SQL Editor -> New query -> paste -> Run.

create table if not exists public.call_debriefs (
    id            bigint generated always as identity primary key,
    session_id    uuid        not null unique,   -- one row per call
    mode          text        not null check (mode in ('solo', 'call')),
    rating        text        not null,
    takeaway      text        not null default '',
    moments       jsonb       not null default '[]'::jsonb,
    follow_up     text        not null default '',
    total_moments integer     not null default 0,
    created_at    timestamptz not null default now(),
    updated_at    timestamptz not null default now()
);

create index if not exists call_debriefs_created_at_idx
    on public.call_debriefs (created_at desc);

-- Summaries are private. Row Level Security is on with no policies, so the public
-- (anon / publishable) key can read and write nothing. The engine runs on your own
-- machine and uses the secret (service_role) key from engine/.env, which bypasses RLS.
alter table public.call_debriefs enable row level security;
grant select, insert, update on public.call_debriefs to service_role;

-- Schema setup for AI Resume ATS

-- 1. Create the analyses table
CREATE TABLE IF NOT EXISTS public.analyses (
    id uuid DEFAULT gen_random_uuid() PRIMARY KEY,
    user_id uuid REFERENCES auth.users(id) ON DELETE CASCADE,
    filename text,
    ats_score numeric,
    keyword_match numeric,
    missing_keywords jsonb,
    created_at timestamp with time zone DEFAULT timezone('utc'::text, now()) NOT NULL,
    analysis_result jsonb
);

-- 2. Enable Row Level Security (RLS)
ALTER TABLE public.analyses ENABLE ROW LEVEL SECURITY;

-- 3. Create policies for users to read and write their own data
CREATE POLICY "Users can insert their own analyses."
    ON public.analyses FOR INSERT
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY "Users can view their own analyses."
    ON public.analyses FOR SELECT
    USING (auth.uid() = user_id);

CREATE POLICY "Users can delete their own analyses."
    ON public.analyses FOR DELETE
    USING (auth.uid() = user_id);

-- Note: The backend uses the service_role key to bypass RLS in some places, 
-- but it's best practice to enable RLS regardless.
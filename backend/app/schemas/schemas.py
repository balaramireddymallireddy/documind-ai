from pydantic import BaseModel, Field, field_validator


class RegisterIn(BaseModel):
    email: str
    password: str = Field(min_length=10, max_length=200)
    display_name: str = Field(default="", max_length=120)

    @field_validator("email")
    @classmethod
    def valid_email(cls, v: str) -> str:
        v = v.strip().lower()
        import re

        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", v) or len(v) > 320:
            raise ValueError("Invalid email address")
        return v

    @field_validator("password")
    @classmethod
    def strong_password(cls, v: str) -> str:
        if len(v) < 10 or not any(c.isdigit() for c in v) or not any(c.isalpha() for c in v):
            raise ValueError("Password must be at least 10 characters and contain letters and digits")
        return v


class LoginIn(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str

    model_config = {"from_attributes": True}


class DocumentOut(BaseModel):
    id: str
    original_filename: str
    content_type: str
    file_ext: str
    file_size: int
    sha256: str
    page_count: int | None
    status: str
    error_message: str
    chunk_count: int
    collection_ids: list[str] = []
    created_at: str | None = None

    model_config = {"from_attributes": True}


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int


class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: str = Field(default="", max_length=500)


class CollectionOut(BaseModel):
    id: str
    name: str
    description: str
    document_count: int = 0

    model_config = {"from_attributes": True}


class ConversationIn(BaseModel):
    title: str = Field(default="New conversation", max_length=200)
    collection_id: str | None = None


class ConversationOut(BaseModel):
    id: str
    title: str
    collection_id: str | None
    created_at: str | None = None
    updated_at: str | None = None

    model_config = {"from_attributes": True}


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: list[dict] = []
    retrieval_meta: dict = {}
    evidence_sufficient: bool = True
    created_at: str | None = None

    model_config = {"from_attributes": True}


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    collection_ids: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    stream: bool = False
    # "auto" | "deterministic" | a validated catalogue model id
    model: str = Field(default="auto", max_length=200)


class CitationOut(BaseModel):
    document_id: str
    document_name: str
    page_number: int | None = None
    section: str = ""
    excerpt: str
    src_index: int = 0


TokenOut.model_rebuild()

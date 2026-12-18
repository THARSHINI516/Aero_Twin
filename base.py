"""
Declarative base for all SQLAlchemy ORM models.

Import `Base` in every ORM model file, then import those model files in
`app/database/models/__init__.py` so Alembic / `Base.metadata.create_all`
can discover them automatically.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared base class for all ORM models."""
    pass

"""llm_providers: model/provider settings edited from the UI (keys encrypted)

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-09

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0004'
down_revision: Union[str, None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'llm_providers',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('kind', sa.String(length=24), nullable=False),
        sa.Column('label', sa.String(length=64), nullable=False),
        sa.Column('base_url', sa.Text(), nullable=False),
        sa.Column('models', sa.JSON(), nullable=False),
        sa.Column('json_mode', sa.String(length=16), nullable=False),
        sa.Column('keys', sa.JSON(), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('kind'),
    )
    with op.batch_alter_table('llm_calls', schema=None) as batch_op:
        batch_op.alter_column('model', existing_type=sa.String(length=64), type_=sa.String(length=128))


def downgrade() -> None:
    with op.batch_alter_table('llm_calls', schema=None) as batch_op:
        batch_op.alter_column('model', existing_type=sa.String(length=128), type_=sa.String(length=64))
    op.drop_table('llm_providers')
